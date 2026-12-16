// Copyright 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions
// are met:
//  * Redistributions of source code must retain the above copyright
//    notice, this list of conditions and the following disclaimer.
//  * Redistributions in binary form must reproduce the above copyright
//    notice, this list of conditions and the following disclaimer in the
//    documentation and/or other materials provided with the distribution.
//  * Neither the name of NVIDIA CORPORATION nor the names of its
//    contributors may be used to endorse or promote products derived
//    from this software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS ``AS IS'' AND ANY
// EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
// PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT OWNER OR
// CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
// EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
// PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
// PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY
// OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
// (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
// OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

#include "cache_manager.h"

#include <openssl/evp.h>

#include <algorithm>
#include <cstdint>

#include "cache_entry.h"
#include "filesystem/api.h"
#include "server_message.h"
#include "shared_library.h"
#include "triton/common/logging.h"

namespace triton { namespace core {

std::string
TritonCacheLibraryName(const std::string& cache_name)
{
#ifdef _WIN32
  return std::string("tritoncache_") + cache_name + ".dll";
#else
  return std::string("libtritoncache_") + cache_name + ".so";
#endif
}

//
// TritonCacheAllocator
//
CacheToResponseAllocator::CacheToResponseAllocator(
    boost::span<InferenceResponse*> responses)
{
  for (const auto& response : responses) {
    responses_.push_back(response);
  }
}

Status
CacheToResponseAllocator::Allocate(TRITONCACHE_CacheEntry* entry)
{
  if (!entry) {
    return Status(Status::Code::INVALID_ARG, "entry is nullptr");
  }

  const auto lentry = reinterpret_cast<CacheEntry*>(entry);
  // Parse cache buffers into responses
  RETURN_IF_ERROR(lentry->DeserializeBuffers(responses_));
  return Status::Success;
}

// NOTE: Bytes-related allocators only used for unit testing currently
Status
CacheToBytesAllocator::Allocate(TRITONCACHE_CacheEntry* entry)
{
  if (!entry) {
    return Status(Status::Code::INVALID_ARG, "entry is nullptr");
  }

  const auto lentry = reinterpret_cast<CacheEntry*>(entry);
  auto& buffers = lentry->MutableBuffers();

  // FIXME: This allocator could be changed in the future to take a vector of
  // destination buffers on construction and copy into those instead. Currently
  // this allocator gives buffer ownership to the CacheEntry object, rather than
  // only using the entry for metadata/communication like everywhere else.

  // NOTE: If the same entry object is re-used for multiple lookups and the
  // entry buffers are not freed between uses, this will leak memory.
  for (auto& iter : buffers) {
    auto& base = iter.first;
    const auto& byte_size = iter.second;

    void* new_base = malloc(byte_size);
    std::memcpy(new_base, base, byte_size);
    base = new_base;
  }

  // Signal entry to free these buffers on destruction
  lentry->FreeBuffersOnExit();
  return Status::Success;
}

BytesToCacheAllocator::BytesToCacheAllocator(
    std::vector<boost::span<Byte>> buffers)
{
  // Span is a read-only view of the underlying buffer, this should only
  // perform a shallow copy of base pointer and size of each span.
  buffers_ = buffers;
}

Status
BytesToCacheAllocator::Allocate(TRITONCACHE_CacheEntry* entry)
{
  if (!entry) {
    return Status(Status::Code::INVALID_ARG, "entry is nullptr");
  }

  const auto lentry = reinterpret_cast<CacheEntry*>(entry);
  auto& cache_buffers = lentry->MutableBuffers();

  if (cache_buffers.size() != buffers_.size()) {
    return Status(
        Status::Code::INTERNAL,
        "Expected number of buffers in cache does not match. Expected: " +
            std::to_string(buffers_.size()) +
            ", received: " + std::to_string(cache_buffers.size()));
  }

  // Copy from allocator provided buffers into cache-allocated buffers
  // that were setup in 'entry' by cache implementation.
  for (size_t i = 0; i < buffers_.size(); i++) {
    auto cache_buffer = cache_buffers[i].first;
    auto cache_buffer_size = cache_buffers[i].second;
    if (buffers_[i].size() != cache_buffer_size) {
      return Status(
          Status::Code::INTERNAL,
          "Expected size of buffer in cache does not match. Expected: " +
              std::to_string(buffers_[i].size()) +
              ", received: " + std::to_string(cache_buffer_size));
    }

    std::memcpy(cache_buffer, buffers_[i].data(), cache_buffer_size);
  }

  return Status::Success;
}

ResponseToCacheAllocator::ResponseToCacheAllocator(
    boost::span<InferenceResponse*> responses)
{
  for (const auto& response : responses) {
    responses_.push_back(response);
  }
}

Status
ResponseToCacheAllocator::Allocate(TRITONCACHE_CacheEntry* entry)
{
  const auto lentry = reinterpret_cast<CacheEntry*>(entry);
  RETURN_IF_ERROR(lentry->SerializeResponses(responses_));
  return Status::Success;
}

//
// TritonCache
//
Status
TritonCache::Create(
    const std::string& name, const std::string& libpath,
    const std::string& cache_config, std::shared_ptr<TritonCache>* cache)
{
  LOG_INFO << "Creating TritonCache with name: '" << name << "', libpath: '"
           << libpath << "', cache_config: '" << cache_config << "'";

  auto lcache = std::shared_ptr<TritonCache>(
      new TritonCache(name, libpath, cache_config));

  RETURN_IF_ERROR(lcache->LoadCacheLibrary());
  RETURN_IF_ERROR(lcache->InitializeCacheImpl());

  *cache = std::move(lcache);
  return Status::Success;
}

TritonCache::TritonCache(
    const std::string& name, const std::string& libpath,
    const std::string& cache_config)
    : name_(name), libpath_(libpath), cache_config_(cache_config)
{
  ClearHandles();
}

TritonCache::~TritonCache()
{
  LOG_VERBOSE(1) << "unloading cache '" << name_ << "'";
  if (fini_fn_) {
    if (cache_impl_) {
      LOG_VERBOSE(1) << "Calling TRITONCACHE_CacheFinalize from: '" << libpath_
                     << "'";
      LOG_TRITONSERVER_ERROR(fini_fn_(cache_impl_), "failed finalizing cache");
    } else {
      LOG_ERROR << "cache implementation handle is nullptr";
    }
  } else {
    LOG_ERROR << "cache finalize function is nullptr";
  }

  if (dlhandle_) {
    std::unique_ptr<SharedLibrary> slib;
    LOG_STATUS_ERROR(SharedLibrary::Acquire(&slib), "~TritonCache");
    LOG_STATUS_ERROR(slib->CloseLibraryHandle(dlhandle_), "~TritonCache");
  }

  ClearHandles();
}

void
TritonCache::ClearHandles()
{
  dlhandle_ = nullptr;
  cache_impl_ = nullptr;
  init_fn_ = nullptr;
  fini_fn_ = nullptr;
  lookup_fn_ = nullptr;
  insert_fn_ = nullptr;
}

Status
TritonCache::LoadCacheLibrary()
{
  LOG_VERBOSE(1) << "Loading cache library: '" << name_ << "' from: '"
                 << libpath_ << "'";
  TritonCacheInitFn_t init_fn;
  TritonCacheFiniFn_t fini_fn;
  TritonCacheLookupFn_t lookup_fn;
  TritonCacheInsertFn_t insert_fn;

  // Load the library and initialize all the entrypoints
  {
    std::unique_ptr<SharedLibrary> slib;
    RETURN_IF_ERROR(SharedLibrary::Acquire(&slib));
    RETURN_IF_ERROR(slib->OpenLibraryHandle(libpath_, &dlhandle_));

    // Cache initialize and finalize functions, required
    RETURN_IF_ERROR(slib->GetEntrypoint(
        dlhandle_, "TRITONCACHE_CacheInitialize", false /* optional */,
        reinterpret_cast<void**>(&init_fn)));
    RETURN_IF_ERROR(slib->GetEntrypoint(
        dlhandle_, "TRITONCACHE_CacheFinalize", false /* optional */,
        reinterpret_cast<void**>(&fini_fn)));
    RETURN_IF_ERROR(slib->GetEntrypoint(
        dlhandle_, "TRITONCACHE_CacheLookup", false /* optional */,
        reinterpret_cast<void**>(&lookup_fn)));
    RETURN_IF_ERROR(slib->GetEntrypoint(
        dlhandle_, "TRITONCACHE_CacheInsert", false /* optional */,
        reinterpret_cast<void**>(&insert_fn)));
  }

  init_fn_ = init_fn;
  fini_fn_ = fini_fn;
  lookup_fn_ = lookup_fn;
  insert_fn_ = insert_fn;
  return Status::Success;
}

Status
TritonCache::InitializeCacheImpl()
{
  if (init_fn_ == nullptr) {
    return Status(Status::Code::NOT_FOUND, "cache init function is nullptr");
  }
  // Initialize cache implementation
  RETURN_IF_TRITONSERVER_ERROR(init_fn_(&cache_impl_, cache_config_.c_str()));

  if (!cache_impl_) {
    return Status(
        Status::Code::INTERNAL, "Failed to initialize cache implementation");
  }

  return Status::Success;
}

namespace {

// OpenSSL 3 repeats the algorithm lookup in EVP_sha256(), so fetch it once.
const EVP_MD*
Sha256()
{
#if OPENSSL_VERSION_MAJOR >= 3
  static EVP_MD* const fetched = EVP_MD_fetch(nullptr, "SHA256", nullptr);
  if (fetched != nullptr) {
    return fetched;
  }
#endif
  return EVP_sha256();
}

}  // namespace

// A hit is served on the key alone, so the key must be collision resistant.
class CacheKeyHasher {
 public:
  CacheKeyHasher() : ctx_(EVP_MD_CTX_new())
  {
    ok_ =
        (ctx_ != nullptr) && (EVP_DigestInit_ex(ctx_, Sha256(), nullptr) == 1);
  }
  ~CacheKeyHasher() { EVP_MD_CTX_free(ctx_); }
  CacheKeyHasher(const CacheKeyHasher&) = delete;
  CacheKeyHasher& operator=(const CacheKeyHasher&) = delete;

  void Update(const void* data, size_t byte_size)
  {
    if (ok_ && (byte_size > 0)) {
      ok_ = (EVP_DigestUpdate(ctx_, data, byte_size) == 1);
    }
  }

  void UpdateInt(uint64_t value)
  {
    unsigned char bytes[sizeof(value)];
    for (size_t i = 0; i < sizeof(bytes); ++i) {
      bytes[i] = static_cast<unsigned char>(value >> (8 * i));
    }
    Update(bytes, sizeof(bytes));
  }

  void UpdateString(const std::string& value)
  {
    UpdateInt(value.size());
    Update(value.data(), value.size());
  }

  Status Finish(std::string* key)
  {
    unsigned char digest[EVP_MAX_MD_SIZE];
    unsigned int digest_size = 0;
    if (!ok_ || (EVP_DigestFinal_ex(ctx_, digest, &digest_size) != 1)) {
      return Status(
          Status::Code::INTERNAL, "Failed to compute response cache key");
    }
    static const char kHex[] = "0123456789abcdef";
    key->clear();
    key->reserve(2 * digest_size);
    for (unsigned int i = 0; i < digest_size; ++i) {
      key->push_back(kHex[digest[i] >> 4]);
      key->push_back(kHex[digest[i] & 0xf]);
    }
    return Status::Success;
  }

 private:
  EVP_MD_CTX* ctx_;
  bool ok_;
};

Status
TritonCache::HashInputBuffers(
    const InferenceRequest::Input* input, CacheKeyHasher* hasher)
{
  // Delimit the tensor data independently of how it is split across buffers.
  hasher->UpdateInt(input->Data()->TotalByteSize());
  // Iterate over each data buffer in input in case of non-contiguous memory
  for (size_t idx = 0; idx < input->DataBufferCount(); ++idx) {
    const void* src_buffer;
    size_t src_byte_size;
    TRITONSERVER_MemoryType src_memory_type;
    int64_t src_memory_type_id;

    RETURN_IF_ERROR(input->DataBuffer(
        idx, &src_buffer, &src_byte_size, &src_memory_type,
        &src_memory_type_id));

    if (src_memory_type != TRITONSERVER_MEMORY_CPU &&
        src_memory_type != TRITONSERVER_MEMORY_CPU_PINNED) {
      return Status(
          Status::Code::INTERNAL,
          "Only input buffers in CPU memory are allowed in cache currently");
    }

    hasher->Update(src_buffer, src_byte_size);
  }

  return Status::Success;
}


Status
TritonCache::HashInputs(const InferenceRequest& request, CacheKeyHasher* hasher)
{
  const auto& inputs = request.ImmutableInputs();
  hasher->UpdateInt(inputs.size());
  auto hash_input = [this, hasher](const InferenceRequest::Input* input) {
    hasher->UpdateString(input->Name());
    hasher->UpdateInt(static_cast<uint64_t>(static_cast<int>(input->DType())));
    // OriginalShape includes the batch dimension, when present.
    const auto& shape = input->OriginalShape();
    hasher->UpdateInt(shape.size());
    for (const auto dim : shape) {
      hasher->UpdateInt(static_cast<uint64_t>(dim));
    }
    return HashInputBuffers(input, hasher);
  };
  if (inputs.size() == 1) {
    return hash_input(inputs.begin()->second);
  }

  // Sort pointers instead of copying names or allocating one map node per
  // input.
  std::vector<const InferenceRequest::Input*> ordered_inputs;
  ordered_inputs.reserve(inputs.size());
  for (const auto& input : inputs) {
    ordered_inputs.push_back(input.second);
  }
  std::sort(
      ordered_inputs.begin(), ordered_inputs.end(),
      [](const InferenceRequest::Input* lhs,
         const InferenceRequest::Input* rhs) {
        return lhs->Name() < rhs->Name();
      });
  for (const auto* input : ordered_inputs) {
    RETURN_IF_ERROR(hash_input(input));
  }

  return Status::Success;
}


void
TritonCache::HashParameters(
    const InferenceRequest& request, CacheKeyHasher* hasher)
{
  const auto& parameters = request.Parameters();
  hasher->UpdateInt(parameters.size());
  auto hash_parameter = [hasher](const InferenceParameter& parameter) {
    hasher->UpdateString(parameter.Name());
    hasher->UpdateInt(
        static_cast<uint64_t>(static_cast<int>(parameter.Type())));
    const auto byte_size = parameter.ValueByteSize();
    hasher->UpdateInt(byte_size);
    hasher->Update(parameter.ValuePointer(), byte_size);
  };
  // The common zero/one-parameter cases need no allocation or sorting.
  if (parameters.size() <= 1) {
    if (!parameters.empty()) {
      hash_parameter(parameters.front());
    }
    return;
  }
  std::vector<const InferenceParameter*> ordered_parameters;
  ordered_parameters.reserve(parameters.size());
  for (const auto& parameter : parameters) {
    ordered_parameters.push_back(&parameter);
  }
  // Ignore ordering of distinct names, retaining the relative order of any
  // duplicate names supplied through the C API.
  std::stable_sort(
      ordered_parameters.begin(), ordered_parameters.end(),
      [](const InferenceParameter* lhs, const InferenceParameter* rhs) {
        return lhs->Name() < rhs->Name();
      });
  for (const auto* parameter : ordered_parameters) {
    hash_parameter(*parameter);
  }
}


Status
TritonCache::Hash(const InferenceRequest& request, std::string* key)
{
  CacheKeyHasher hasher;
  // Version tag so a future change of the key layout cannot alias this one.
  hasher.UpdateString("triton-response-cache-key-v2");
  hasher.UpdateString(request.ModelNamespace());
  // Add request model name to hash
  hasher.UpdateString(request.ModelName());
  // Add request model version to hash
  hasher.UpdateInt(static_cast<uint64_t>(request.ActualModelVersion()));
  RETURN_IF_ERROR(HashInputs(request, &hasher));
  HashParameters(request, &hasher);
  // The normalized output set is ordered and includes all model outputs when
  // the client does not explicitly request a subset.
  const auto& outputs = request.ImmutableRequestedOutputs();
  hasher.UpdateInt(outputs.size());
  for (const auto& output : outputs) {
    hasher.UpdateString(output);
  }
  return hasher.Finish(key);
}

Status
TritonCache::Insert(
    CacheEntry* entry, const std::string& key, TRITONCACHE_Allocator* allocator)
{
  LOG_VERBOSE(2) << "Inserting at cache key: " << key;
  if (insert_fn_ == nullptr) {
    return Status(Status::Code::INTERNAL, "cache insert function is nullptr");
  }

  if (allocator == nullptr) {
    return Status(Status::Code::INVALID_ARG, "allocator is nullptr");
  }

  const auto opaque_entry = reinterpret_cast<TRITONCACHE_CacheEntry*>(entry);
  RETURN_IF_TRITONSERVER_ERROR(
      insert_fn_(cache_impl_, key.c_str(), opaque_entry, allocator));
  return Status::Success;
}

Status
TritonCache::Insert(
    std::vector<boost::span<Byte>> buffers, const std::string& key)
{
  std::unique_ptr<CacheEntry> entry = std::make_unique<CacheEntry>();
  RETURN_IF_ERROR(entry->SetBufferSizes(buffers));

  auto allocator = BytesToCacheAllocator(buffers);
  auto opaque_allocator = reinterpret_cast<TRITONCACHE_Allocator*>(&allocator);
  return Insert(entry.get(), key, opaque_allocator);
}

Status
TritonCache::Insert(
    boost::span<InferenceResponse*> responses, const std::string& key)
{
  std::unique_ptr<CacheEntry> entry = std::make_unique<CacheEntry>();
  RETURN_IF_ERROR(entry->SetBufferSizes(responses));

  auto allocator = ResponseToCacheAllocator(responses);
  auto opaque_allocator = reinterpret_cast<TRITONCACHE_Allocator*>(&allocator);
  return Insert(entry.get(), key, opaque_allocator);
}

Status
TritonCache::Insert(InferenceResponse* response, const std::string& key)
{
  if (!response) {
    return Status(Status::Code::INVALID_ARG, "response is nullptr");
  }

  return Insert({&response, 1}, key);
}

Status
TritonCache::Lookup(
    const std::string& key, CacheEntry* entry, TRITONCACHE_Allocator* allocator)
{
  LOG_VERBOSE(2) << "Looking up cache key: " << key;
  if (lookup_fn_ == nullptr) {
    return Status(Status::Code::INTERNAL, "lookup function is nullptr");
  }

  if (allocator == nullptr) {
    return Status(Status::Code::INVALID_ARG, "allocator is nullptr");
  }

  auto opaque_entry = reinterpret_cast<TRITONCACHE_CacheEntry*>(entry);
  RETURN_IF_TRITONSERVER_ERROR(
      lookup_fn_(cache_impl_, key.c_str(), opaque_entry, allocator));
  return Status::Success;
}

// NOTE: Used for unit testing
Status
TritonCache::Lookup(const std::string& key, CacheEntry* entry)
{
  // Create allocator to copy directly from cache to byte buffers
  auto allocator = CacheToBytesAllocator();
  auto opaque_allocator = reinterpret_cast<TRITONCACHE_Allocator*>(&allocator);
  return Lookup(key, entry, opaque_allocator);
}

// NOTE: Multiple responses won't be expected until supporting decoupled
// or sequence models.
Status
TritonCache::Lookup(
    boost::span<InferenceResponse*> responses, const std::string& key)
{
  auto lentry = std::make_unique<CacheEntry>();
  // Create response allocator to copy directly from cache to response buffers
  auto allocator = CacheToResponseAllocator(responses);
  auto opaque_allocator = reinterpret_cast<TRITONCACHE_Allocator*>(&allocator);
  RETURN_IF_ERROR(Lookup(key, lentry.get(), opaque_allocator));
  return Status::Success;
}

Status
TritonCache::Lookup(InferenceResponse* response, const std::string& key)
{
  if (!response) {
    return Status(Status::Code::INVALID_ARG, "response is nullptr");
  }
  return Lookup({&response, 1}, key);
}

//
// TritonCacheManager
//

static std::weak_ptr<TritonCacheManager> cache_manager_;
static std::mutex mu_;

Status
TritonCacheManager::Create(
    std::shared_ptr<TritonCacheManager>* manager, std::string cache_dir)
{
  std::lock_guard<std::mutex> lock(mu_);

  // If there is already a manager then we just use it
  *manager = cache_manager_.lock();
  if (*manager != nullptr) {
    return Status::Success;
  }

  if (cache_dir.empty()) {
    return Status(
        Status::Code::INVALID_ARG, "cache directory can not be empty");
  }

  LOG_VERBOSE(1) << "Create CacheManager with cache_dir: '" << cache_dir << "'";
  manager->reset(new TritonCacheManager(cache_dir));
  cache_manager_ = *manager;

  return Status::Success;
}

Status
TritonCacheManager::CreateCache(
    const std::string& name, const std::string& cache_config,
    std::shared_ptr<TritonCache>* cache)
{
  std::lock_guard<std::mutex> lock(mu_);

  if (cache_ != nullptr) {
    return Status(
        Status::Code::ALREADY_EXISTS,
        "TritonCacheManager already holds a cache");
  }

  // Get the path to the cache shared library. Search path is global
  // cache directory.
  const std::vector<std::string> search_paths = {JoinPath({cache_dir_, name})};

  // Triton will only use a single cache library path for now,
  // regardless of implementation.
  std::string cache_libname = TritonCacheLibraryName(name);
  std::string libpath = "";
  for (const auto& path : search_paths) {
    const auto full_path = JoinPath({path, cache_libname});
    bool exists = false;
    RETURN_IF_ERROR(FileExists(full_path, &exists));
    if (exists) {
      libpath = full_path;
      break;
    }
  }

  if (libpath.empty()) {
    return Status(
        Status::Code::INVALID_ARG, "unable to find '" + cache_libname +
                                       "' for cache. Searched: " + cache_dir_);
  }

  RETURN_IF_ERROR(TritonCache::Create(name, libpath, cache_config, &cache_));
  *cache = cache_;
  return Status::Success;
}

}}  // namespace triton::core
