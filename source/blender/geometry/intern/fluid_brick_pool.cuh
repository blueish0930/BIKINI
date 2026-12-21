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
        unsigned long long retain=512ull<<20;
        cudaMemPoolSetAttribute(pool,cudaMemPoolAttrReleaseThreshold,&retain);
      }
      else cudaGetLastError();
    }
  }
  last=dev;
  return current=pool;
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
