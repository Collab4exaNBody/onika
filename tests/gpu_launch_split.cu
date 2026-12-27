/*
Licensed to the Apache Software Foundation (ASF) under one
or more contributor license agreements.  See the NOTICE file
distributed with this work for additional information
regarding copyright ownership.  The ASF licenses this file
to you under the Apache License, Version 2.0 (the
"License"); you may not use this file except in compliance
with the License.  You may obtain a copy of the License at

  http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing,
software distributed under the License is distributed on an
"AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
KIND, either express or implied.  See the License for the
specific language governing permissions and limitations
under the License.
*/

// 1D, 2D and 3D GPU launches: every element must be processed exactly once, by a full block, and nothing outside the range.
// 1D launches above ParallelExecutionContext::s_gpu_max_launch_threads are split. The limit applies to each dimension:
// 2D and 3D launches may have more threads in total, and are refused (fatal error) if one dimension is above it.
// The large cases have more than 2^32 threads.
//   gpu_launch_split         all cases, returns 1 if one fails
//   gpu_launch_split refused a 2D launch above the limit in y: must stop with an error (run by the first form)
//   gpu_launch_split raw     large case as a single launch, for information: shows what the GPU runtime does beyond its limit

#include <onika/app/api.h>
#include <onika/cuda/cuda_context.h>
#include <onika/memory/allocator.h>
#include <onika/parallel/block_parallel_for.h>
#include <onika/parallel/parallel_execution_queue.h>

#include <cstdint>
#include <cstdio>
#include <iostream>
#include <limits>
#include <string>

struct CountVisitsFunctor
{
  uint32_t * m_visits = nullptr;
  // each thread of the block adds 1 only if all_threads, else the first thread does
  bool m_all_threads = false;
  ONIKA_HOST_DEVICE_FUNC inline void operator () ( ssize_t i ) const
  {
    if( m_all_threads ) { ONIKA_CU_ATOMIC_ADD( m_visits[i] , uint32_t(1) ); }
    else if( ONIKA_CU_THREAD_IDX == 0 ) { m_visits[i] += 1; }
  }
};

// 2D and 3D: array of m_nx x m_ny x m_nz counters, followed by one counter of the elements outside of it
struct CountVisitsNDFunctor
{
  uint32_t * m_visits = nullptr;
  ssize_t m_nx = 0 , m_ny = 0 , m_nz = 0;
  bool m_all_threads = false;
  ONIKA_HOST_DEVICE_FUNC inline void operator () ( const onikaInt3_t& c ) const
  {
    const bool in = c.x >= 0 && c.x < m_nx && c.y >= 0 && c.y < m_ny && c.z >= 0 && c.z < m_nz;
    const ssize_t i = in ? ( ( c.z * m_ny + c.y ) * m_nx + c.x ) : ( m_nx * m_ny * m_nz );
    if( m_all_threads || ! in ) { ONIKA_CU_ATOMIC_ADD( m_visits[i] , uint32_t(1) ); }
    else if( ONIKA_CU_THREAD_IDX == 0 ) { m_visits[i] += 1; }
  }
};

namespace onika { namespace parallel {
  template<> struct BlockParallelForFunctorTraits<CountVisitsFunctor> { static inline constexpr bool CudaCompatible = true; };
  template<> struct BlockParallelForFunctorTraits<CountVisitsNDFunctor> { static inline constexpr bool CudaCompatible = true; };
} }

int main(int argc,char*argv[])
{
  using namespace onika::parallel;
  using onika::cuda::CudaContext;
  const bool raw = argc > 1 && std::string(argv[1]) == "raw";

  onika::app::ApplicationConfiguration config = {};
  onika::app::intialize_openmp( config );
  onika::app::initialize_gpu( config );
  auto * cu_ctx = CudaContext::default_cuda_ctx();
  const bool gpu = cu_ctx != nullptr && cu_ctx->has_devices();

  auto & pq = ParallelExecutionQueue::default_queue();
  ParallelExecutionContextAllocator peca;
  auto pec = [&]() { return peca.create( "gpu_launch_split" , "count" , &pq , cu_ctx , 0 ); };

  onika::memory::CudaMMVector<uint32_t> visits;
  int failed = 0;
  // elements [start;end[ of an array with margins, or every other element through an index list
  auto run = [&]( const char* name , size_t limit , ssize_t start , ssize_t end , unsigned int block , bool all_threads , bool list )
  {
    ParallelExecutionContext::s_gpu_max_launch_threads = limit;
    BlockParallelForOptions opts = {};
    opts.max_block_size = block;
    const size_t threads = gpu ? std::min( size_t(block) , std::min( size_t(ONIKA_CU_MAX_THREADS_PER_BLOCK) , size_t(ParallelExecutionContext::gpu_block_size()) ) ) : 1;
    const size_t n = end - start;
    const size_t max_blocks = ParallelExecutionContext::gpu_max_launch_blocks( threads );
    const ssize_t stride = list ? 2 : 1;
    visits.assign( size_t(end) * stride + 8 , 0 );
    CountVisitsFunctor func = { visits.data() , all_threads };
    if( list )
    {
      onika::memory::CudaMMVector<ssize_t> idx( end );
      for(ssize_t i=0;i<end;i++) idx[i] = 2 * i;
      ParallelExecutionSpace<1,1> space = { {start} , {end} , { idx.data() , idx.size() } };
      block_parallel_for( space , func , pec() , opts );
    }
    else
    {
      ParallelExecutionSpace<1> space = { {start} , {end} };
      block_parallel_for( space , func , pec() , opts );
    }
    const uint32_t expected = all_threads ? threads : 1;
    size_t bad = 0;
    for(size_t i=0;i<visits.size();i++)
    {
      const bool in = i >= size_t(start*stride) && i < size_t(end*stride) && ( i % stride ) == 0;
      if( visits[i] != ( in ? expected : 0 ) ) ++ bad;
    }
    std::cout << name << ": " << n << " elements x " << threads << " threads = " << n*threads << " , " << ( gpu ? ( n + max_blocks - 1 ) / max_blocks : 0 )
              << " launch(es) , wrong elements: " << bad << ( bad==0 ? "" : "  FAILED" ) << std::endl;
    if( bad != 0 ) ++ failed;
  };

  // 2D or 3D range [start;end[ (nd template argument), array with a margin of 2 elements in each dimension of the range
  auto run_nd = [&]( auto nd , const char* name , size_t limit , onikaInt3_t start , onikaInt3_t end , onikaDim3_t block , bool all_threads )
  {
    constexpr unsigned int ND = decltype(nd)::value;
    ParallelExecutionContext::s_gpu_max_launch_threads = limit;
    ParallelExecutionContext::s_gpu_block_dims = block;
    const size_t threads = gpu ? size_t(block.x) * block.y * ( ND == 3 ? block.z : 1 ) : 1;
    ParallelExecutionSpace<ND> space = {};
    space.m_start[0] = start.x; space.m_end[0] = end.x;
    space.m_start[1] = start.y; space.m_end[1] = end.y;
    if constexpr ( ND == 3 ) { space.m_start[2] = start.z; space.m_end[2] = end.z; }
    else { start.z = 0; end.z = 1; }
    const ssize_t nx = end.x + 2 , ny = end.y + 2 , nz = end.z + ( ND == 3 ? 2 : 0 );
    visits.assign( nx * ny * nz + 1 , 0 );
    block_parallel_for( space , CountVisitsNDFunctor{ visits.data() , nx , ny , nz , all_threads } , pec() );
    const uint32_t expected = all_threads ? threads : 1;
    size_t bad = 0 , n = 0;
    for(ssize_t k=0;k<nz;k++) for(ssize_t j=0;j<ny;j++) for(ssize_t i=0;i<nx;i++)
    {
      const bool in = i >= start.x && i < end.x && j >= start.y && j < end.y && k >= start.z && k < end.z;
      if( in ) ++ n;
      if( visits[ ( k * ny + j ) * nx + i ] != ( in ? expected : 0 ) ) ++ bad;
    }
    const uint32_t outside = visits[ nx * ny * nz ];
    const bool ok = bad == 0 && outside == 0;
    std::cout << name << ": " << n << " elements x " << threads << " threads = " << n*threads << " , wrong elements: " << bad
              << " , visits outside: " << outside << ( ok ? "" : "  FAILED" ) << std::endl;
    if( ! ok ) ++ failed;
  };
  constexpr std::integral_constant<unsigned int,2> d2 = {};
  constexpr std::integral_constant<unsigned int,3> d3 = {};

  constexpr size_t hw = ParallelExecutionContext::GPU_MAX_LAUNCH_THREADS;
  constexpr ssize_t large = 70'000'000;   // x 64 threads = 1.04 x 2^32, x 128 = 2.1 x 2^32
  std::cout << "gpu_launch_split: " << ( gpu ? "GPU" : "no GPU, OpenMP execution" ) << std::endl;
  if( argc > 1 && std::string(argv[1]) == "refused" )
  {
    run_nd( d2 , "2D, above the limit in y" , 100 * 8 , {0,0,0} , {50,101,0} , {8,8,1} , true );
    return 0;   // not refused
  }
  if( raw )
  {
    run( "single launch, 64"  , std::numeric_limits<size_t>::max() , 0 , large , 64  , false , false );
    run( "single launch, 128" , std::numeric_limits<size_t>::max() , 0 , large , 128 , false , false );
    return 0;
  }
  run( "one launch"          , hw        , 0 , 1000 , 64 , true , false );
  run( "exact multiple"      , 100 * 64  , 0 , 1000 , 64 , true , false );
  run( "remainder"           , 77 * 64+5 , 0 , 1000 , 64 , true , false );
  run( "offset start"        , 77 * 64   , 13 , 1000 , 64 , true , false );
  run( "limit below a block" , 10        , 3 , 50   , 64 , true , false );
  run( "index list"          , 77 * 64   , 13 , 1000 , 64 , true , true );
  run( "large, 64"           , hw        , 0 , large , 64  , false , false );
  run( "large, 128"          , hw        , 0 , large , 128 , false , false );
  run( "empty"               , hw        , 5 , 5 , 64  , true , false );

  run_nd( d2 , "2D"                    , hw      , {0,0,0} , {31,17,0}   , {8,8,4} , true );   // block z size not used in 2D
  run_nd( d2 , "2D, offset start"      , hw      , {3,5,0} , {31,17,0}   , {8,4,1} , true );
  run_nd( d2 , "2D, at the limit"      , 100 * 8 , {0,0,0} , {100,100,0} , {8,8,1} , true );
  run_nd( d2 , "2D, empty in y"        , hw      , {0,4,0} , {31,4,0}    , {8,8,1} , true );
# ifdef ONIKA_HIP_VERSION
  run_nd( d2 , "2D, 70000 in y"        , hw      , {0,0,0} , {3,70000,0} , {8,8,1} , true );   // refused with Cuda (65535 at most)
# endif
  run_nd( d2 , "2D, large"             , hw      , {0,0,0} , {8400,8400,0} , {8,8,1} , false );
  run_nd( d3 , "3D"                    , hw      , {0,0,0} , {13,11,7}   , {4,4,4} , true );
  run_nd( d3 , "3D, offset start"      , hw      , {2,3,1} , {13,11,7}   , {8,4,2} , true );
  run_nd( d3 , "3D, at the limit"      , 20 * 4  , {0,0,0} , {20,20,20}  , {4,4,4} , true );
  run_nd( d3 , "3D, empty in z"        , hw      , {0,0,5} , {13,11,5}   , {4,4,4} , true );
  run_nd( d3 , "3D, large"             , hw      , {0,0,0} , {420,420,400} , {4,4,4} , false );
  if( gpu )
  {
    // in another process, the error is fatal
    std::string output;
    if( FILE * p = popen( ( std::string("'") + argv[0] + "' refused 2>&1" ).c_str() , "r" ) )
    {
      char line[1024];
      while( fgets( line , sizeof(line) , p ) != nullptr ) output += line;
      pclose( p );
    }
    const bool refused = output.find("GPU launch too large") != std::string::npos;
    std::cout << "2D, above the limit in y: " << ( refused ? "refused" : "not refused  FAILED, output:\n"+output ) << std::endl;
    if( ! refused ) ++ failed;
  }
  std::cout << ( failed==0 ? "all cases pass" : "FAILED" ) << std::endl;
  return failed==0 ? 0 : 1;
}
