/* SPDX-License-Identifier: GPL-2.0-or-later */
#pragma once
#include <cuda_runtime.h>
#include <mutex>
#include <unordered_map>
#include <cstdio>
#include <cstdlib>
namespace fluid_pages {
// Shared by the tile-major Pyro and FLIP fields. Particle and transfer
// buffers have different lifetimes and keep their own allocation policies.
inline cudaMemPool_t get()
{
  int dev=-1;
  if(cudaGetDevice(&dev)!=cudaSuccess) return nullptr;
  static thread_local int last=-1;
  static thread_local cudaMemPool_t current=nullptr;
  if(last==dev) return current;
  static std::mutex lock;
  static auto *entries=new std::unordered_map<int,cudaMemPool_t>();
  std::lock_guard<std::mutex> guard(lock);
  auto &pool=(*entries)[dev];
  if(!pool && !std::getenv("GN_FLUID_LEGACY_ALLOC")) {
    int supported=0;
    if(cudaDeviceGetAttribute(&supported,cudaDevAttrMemoryPoolsSupported,dev)==cudaSuccess && supported){
      cudaMemPoolProps props{};
      props.allocType=cudaMemAllocationTypePinned;
      props.location.type=cudaMemLocationTypeDevice;
      props.location.id=dev;
      if(cudaMemPoolCreate(&pool,&props)==cudaSuccess){
        unsigned long long retain = 256ull << 20;
        if (const char *env_mb = std::getenv("GN_FLUID_POOL_RETAIN_MB")) {
          const long long mb = std::atoll(env_mb);
          if (mb >= 0) {
            retain = static_cast<unsigned long long>(mb) << 20;
          }
        }
        else {
          size_t free_b = 0;
          size_t total_b = 0;
          if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && total_b > 0) {
            if (total_b <= (size_t(8) << 30)) {
              /* On 6-8 GiB WDDM GPUs (where Vulkan/display already takes ~1.4 GiB),
               * keeping >256 MiB retained in the CUDA mempool starves sibling pools
               * (FLIP Surface / Pyro snapshots) and triggers multi-second PCIe paging. */
              retain = 256ull << 20;
            }
            else if (total_b <= (size_t(12) << 30)) {
              retain = 512ull << 20;
            }
            else {
              retain = 1024ull << 20;
            }
          }
          else {
            cudaGetLastError();
          }
        }
        cudaMemPoolSetAttribute(pool,cudaMemPoolAttrReleaseThreshold,&retain);
      }
      else cudaGetLastError();
    }
  }
  last=dev;
  return current=pool;
}

inline void trim(const size_t min_bytes = 0)
{
  cudaMemPool_t p = get();
  if (p != nullptr) {
    if (cudaMemPoolTrimTo(p, min_bytes) != cudaSuccess) {
      cudaGetLastError();
    }
  }
}
struct Batch {
  cudaStream_t stream;
  cudaMemPool_t pool;
  const char *solver;
  int tiles;
  Batch(cudaStream_t s,const char *name,int n):stream(s),pool(get()),solver(name),tiles(n){}
  ~Batch(){
    if(pool && std::getenv("GN_FLUID_POOL_LOG")){
      unsigned long long used=0,reserved=0;
      cudaMemPoolGetAttribute(pool,cudaMemPoolAttrUsedMemCurrent,&used);
      cudaMemPoolGetAttribute(pool,cudaMemPoolAttrReservedMemCurrent,&reserved);
      fprintf(stderr,"[GNBrick] %s tiles=%d used=%llu reserved=%llu\n",solver,tiles,used,reserved);
    }
  }
};
} // namespace fluid_pages
