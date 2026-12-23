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
#pragma once

#include <onika/parallel/block_parallel_for_functor.h>
#include <onika/cuda/cuda_error.h>
#include <onika/parallel/parallel_execution_stream.h>
#include <onika/parallel/parallel_execution_debug.h>
#include <omp.h>

#include <algorithm>
#include <condition_variable>
#include <limits>

namespace onika
{
  namespace parallel
  {

    struct ExecOpenMPTaskCallbackInfo
    {
      std::condition_variable m_cv;
      std::mutex m_mutex;
      bool m_task_start = false;
      bool m_task_done = false;
    };

    // ========================== GPU execution kernels ==========================

    static inline void pec_execute_gpu_epilog_cb( onikaStream_t stream,  onikaError_t status, void*  userData )
    {
      const ParallelExecutionContext * pec = reinterpret_cast<const ParallelExecutionContext *>( userData );
      const auto & func = get_block_parallel_functor( pec );
      func.execute_gpu_epilog(pec);
    }

    // GPU execution kernel for fixed size grid, using workstealing element assignment to blocks
    template<class ElementCoordRangeT, class FuncT>
    ONIKA_DEVICE_KERNEL_FUNC
    ONIKA_DEVICE_KERNEL_BOUNDS(ONIKA_CU_MAX_THREADS_PER_BLOCK,ONIKA_CU_MIN_BLOCKS_PER_SM)
    ONIKA_STATIC_INLINE_KERNEL
    void block_parallel_for_gpu_kernel_workstealing( uint64_t N, GPUKernelExecutionScratch* scratch, const ElementCoordRangeT idx, ONIKA_CU_GRID_CONSTANT const FuncT func )
    {
#     ifdef ONIKA_GPU_DEVICE_COMPILE
      using ElementCoordT = std::remove_cv_t< std::remove_reference_t< decltype(idx[0]) > >;
      static constexpr unsigned int ElemND = element_coord_nd_v<ElementCoordT>;
      
      // avoid use of compute buffer when possible
      ONIKA_CU_BLOCK_SHARED unsigned int i;
      do
      {
        if( ONIKA_CU_THREAD_IDX == 0 )
        {
          i = ONIKA_CU_ATOMIC_ADD( scratch->counters[GPUKernelExecutionScratch::WORKSTEALING_COUNTER] , 1u );
        }
        ONIKA_CU_BLOCK_SYNC();
        if( i < N )
        {
          if constexpr (ElemND==0) func( i );
          if constexpr (ElemND>=1) func( idx[i] );
        }
      }
      while( i < N );
#     endif
    }

    // GPU execution kernel for adaptable size grid, a.k.a. conventional Cuda kernel execution on N element blocks
    template<class ElementCoordRangeT, class FuncT>
    ONIKA_DEVICE_KERNEL_FUNC
    ONIKA_DEVICE_KERNEL_BOUNDS(ONIKA_CU_MAX_THREADS_PER_BLOCK,ONIKA_CU_MIN_BLOCKS_PER_SM)
    ONIKA_STATIC_INLINE_KERNEL
    void block_parallel_for_gpu_kernel_regulargrid( const ElementCoordRangeT idx , ONIKA_CU_GRID_CONSTANT const FuncT func , ONIKA_CU_GRID_CONSTANT const unsigned int start )
    {
#     ifdef ONIKA_GPU_DEVICE_COMPILE
      using ElementCoordT = std::remove_cv_t< std::remove_reference_t< decltype(idx[0]) > >;
      static constexpr unsigned int ElemND = element_coord_nd_v<ElementCoordT>;
      if constexpr (ElemND==0) func( start + ONIKA_CU_BLOCK_IDX );
      if constexpr (ElemND>=1) func( idx[ start + ONIKA_CU_BLOCK_IDX ] );
#     endif
    }

    template< class FuncT>
    ONIKA_DEVICE_KERNEL_FUNC
    ONIKA_DEVICE_KERNEL_BOUNDS(ONIKA_CU_MAX_THREADS_PER_BLOCK,ONIKA_CU_MIN_BLOCKS_PER_SM)
    ONIKA_STATIC_INLINE_KERNEL
    void block_parallel_for_gpu_kernel_regulargrid_3D( ONIKA_CU_GRID_CONSTANT const FuncT func , ONIKA_CU_GRID_CONSTANT const onikaInt3_t start_coord )
    {
#     ifdef ONIKA_GPU_DEVICE_COMPILE
      func( start_coord + ONIKA_CU_BLOCK_COORD );
#     endif
    }



    // =============== Execution functor adapter for Cuda, OpenMP parallel and OpenMP tasks ==========================

    template<class FuncT, bool GPUSupport , unsigned int ND=1, unsigned int ElemND=0, class ElementListT = std::span< const element_coord_t<ElemND> > >
    class BlockParallelForHostAdapter : public BlockParallelForHostFunctor
    {
      static_assert( !GPUSupport || gpu_frontend_compiler() );

      // what is he dimensionality of processed elements ?
      static inline constexpr unsigned int FuncParamDim = ( ElemND==0 ) ? ND : ElemND ;
      static_assert( FuncParamDim>=1 && FuncParamDim<=3 );
      using FuncParamType = std::conditional_t< FuncParamDim==1 , ssize_t , onikaInt3_t >;
      using ParExecSpaceT = ParallelExecutionSpace<ND,ElemND,ElementListT>;

      static inline constexpr bool functor_has_prolog            = lambda_is_compatible_with_v<FuncT,void,block_parallel_for_prolog_t>;
      static inline constexpr bool functor_has_prolog_stream     = lambda_is_compatible_with_v<FuncT,void,block_parallel_for_prolog_t,ParallelExecutionStream*>;
      static inline constexpr bool functor_has_cpu_prolog        = lambda_is_compatible_with_v<FuncT,void,block_parallel_for_cpu_prolog_t>;
      static inline constexpr bool functor_has_gpu_prolog        = lambda_is_compatible_with_v<FuncT,void,block_parallel_for_gpu_prolog_t>;
      static inline constexpr bool functor_has_gpu_prolog_stream = lambda_is_compatible_with_v<FuncT,void,block_parallel_for_gpu_prolog_t,ParallelExecutionStream*>;

      static inline constexpr bool functor_has_epilog            = lambda_is_compatible_with_v<FuncT,void,block_parallel_for_epilog_t>;
      static inline constexpr bool functor_has_epilog_stream     = lambda_is_compatible_with_v<FuncT,void,block_parallel_for_epilog_t,ParallelExecutionStream*>;
      static inline constexpr bool functor_has_cpu_epilog        = lambda_is_compatible_with_v<FuncT,void,block_parallel_for_cpu_epilog_t>;
      static inline constexpr bool functor_has_gpu_epilog        = lambda_is_compatible_with_v<FuncT,void,block_parallel_for_gpu_epilog_t>;
      static inline constexpr bool functor_has_gpu_epilog_stream = lambda_is_compatible_with_v<FuncT,void,block_parallel_for_gpu_epilog_t,ParallelExecutionStream*>;
      
      static inline constexpr bool functor_is_single_task = lambda_is_compatible_with_v<FuncT,void,block_parallel_for_single_task_t>;

      static_assert( lambda_is_compatible_with_v<FuncT,void,FuncParamType> || functor_is_single_task , "User defined functor is not compatible with execution space");
      static_assert( !GPUSupport || !functor_is_single_task );

      const FuncT m_func;
      const ParExecSpaceT m_parallel_space;

    public:
      inline BlockParallelForHostAdapter( const FuncT& f , const ParExecSpaceT& ps ) : m_func(f) , m_parallel_space(ps) {}

      // parallel execution space info
      inline unsigned int execution_space_ndims() const override final { return m_parallel_space.space_nd(); }
      inline size_t execution_space_nitems() const override final { return m_parallel_space.number_of_items(); }
      inline bool is_single_task() const override final { return functor_is_single_task; }
      inline size_t execution_space_range(ssize_t * buf, size_t bufsz) const override final
      {
        return coord_range_to_array(buf,bufsz,m_parallel_space.m_start,m_parallel_space.m_end);
      }

      // ================ GPU execution interface ======================

      // GPU execution prolog
      inline void stream_gpu_initialize(ParallelExecutionContext* pec , ParallelExecutionStream* pes) const override final
      {
        if constexpr ( GPUSupport )
        {
#         ifdef ONIKA_ENABLE_KERNEL_DEBUG_INFO
          ONIKA_CU_STREAM_HOST_FUNC( pes->m_cu_stream , dmesg_exec_gpu , pec );
#         endif
          if constexpr ( functor_has_gpu_prolog ) { m_func( block_parallel_for_gpu_prolog_t{} ); }
          else if constexpr ( functor_has_gpu_prolog_stream ) { m_func( block_parallel_for_gpu_prolog_t{} , pes ); }
          else if constexpr ( functor_has_prolog ) { m_func( block_parallel_for_prolog_t{} ); }
          else if constexpr ( functor_has_prolog_stream ) { m_func( block_parallel_for_prolog_t{} , pes ); }
          
        }
        else { fatal_error() << "called stream_gpu_initialize with no GPU support" << std::endl; }
      }

      // GPU execution kernel call
      inline void stream_gpu_kernel(ParallelExecutionContext* pec, ParallelExecutionStream* pes) const override final
      {
        if constexpr ( GPUSupport )
        {
          // launch compute kernel
          const size_t N = m_parallel_space.m_end[0] - m_parallel_space.m_start[0];
          onikaInt3_t block_offset = { m_parallel_space.m_start[0], 0, 0 };
          if constexpr ( ND >= 2 ) block_offset.y = m_parallel_space.m_start[1];
          if constexpr ( ND >= 3 ) block_offset.z =  m_parallel_space.m_start[2];
          if constexpr ( ND == 1 )
          {
            // block indices are 32 bits wide in the kernels
            if( m_parallel_space.m_start[0] < 0 || m_parallel_space.m_end[0] > ssize_t(std::numeric_limits<unsigned int>::max()) )
            {
              fatal_error() << "GPU parallel range ["<<m_parallel_space.m_start[0]<<";"<<m_parallel_space.m_end[0]<<"[ does not fit in 32 bits block indices" << std::endl;
            }
          }
          if( pec->m_grid_size.x > 0 )
          {
            if constexpr ( ND == 1 )
            {
              ONIKA_CU_LAUNCH_KERNEL(pec->m_grid_size.x,pec->m_block_size.x,0,pes->m_cu_stream, block_parallel_for_gpu_kernel_workstealing, N, pec->m_cuda_scratch.get(), m_parallel_space.m_elements, m_func );
            }
            else
            {
              fatal_error() << "Work stealing GPU execution only supported for 1D kernels" << std::endl;
            }
          }
          else
          {
            // empty range: nothing to launch, as with OpenMP (a grid with a null dimension is an error)
            for(unsigned int d=0; d<ND; d++) if( m_parallel_space.m_end[d] <= m_parallel_space.m_start[d] ) return;
            if constexpr ( ND == 1 )
            {
              // A launch is limited to 2^32-1 threads (see gpu_max_launch_blocks): larger ranges are split in several launches,
              // executed one after the other in the same stream. Each block still processes the same element.
              // Within the functor, ONIKA_CU_BLOCK_IDX restarts from 0 at each launch.
              const size_t max_blocks = ParallelExecutionContext::gpu_max_launch_blocks( pec->m_block_size.x );
              for(size_t first=0; first<N; first+=max_blocks)
              {
                const size_t n_blocks = std::min( max_blocks , N - first );
                const unsigned int launch_start = m_parallel_space.m_start[0] + first;
                ONIKA_CU_LAUNCH_KERNEL(n_blocks,pec->m_block_size.x,0,pes->m_cu_stream, block_parallel_for_gpu_kernel_regulargrid, m_parallel_space.m_elements, m_func, launch_start );
              }
            }
            else if constexpr ( ND > 1 )
            {
              static_assert( ElemND == 0 , "element indices must be 1D" );
              onikaDim3_t exec_grid_size = { static_cast<unsigned int>( m_parallel_space.m_end[0] - m_parallel_space.m_start[0] )
                                           , static_cast<unsigned int>( m_parallel_space.m_end[1] - m_parallel_space.m_start[1] )
                                           , 1 };
              if constexpr ( ND >= 3 ) exec_grid_size.z = static_cast<unsigned int>( m_parallel_space.m_end[2] - m_parallel_space.m_start[2] );
              // the limit applies to each dimension. not split: 2D/3D ranges are grids of cells, far below it
              if( exec_grid_size.x > ParallelExecutionContext::gpu_max_launch_blocks( pec->m_block_size.x )
               || exec_grid_size.y > ParallelExecutionContext::gpu_max_launch_blocks( pec->m_block_size.y , false )
               || exec_grid_size.z > ParallelExecutionContext::gpu_max_launch_blocks( pec->m_block_size.z , false ) )
              {
                fatal_error() << "GPU launch too large: grid=("<<exec_grid_size.x<<","<<exec_grid_size.y<<","<<exec_grid_size.z<<") , block=("
                              <<pec->m_block_size.x<<","<<pec->m_block_size.y<<","<<pec->m_block_size.z<<")" << std::endl;
              }
              //lout << "Kernel execute grid=("<<exec_grid_size.x<<","<<exec_grid_size.y<<","<<exec_grid_size.z<<") , block=("<<pec->m_block_size.x<<","<<pec->m_block_size.y<<","<<pec->m_block_size.z<<")" << std::endl;
              ONIKA_CU_LAUNCH_KERNEL(exec_grid_size , pec->m_block_size , 0 , pes->m_cu_stream , block_parallel_for_gpu_kernel_regulargrid_3D, m_func, block_offset );
            }
          }
        }
        else
        {
          fatal_error() << "called stream_gpu_kernel with no GPU support" << std::endl;
        }
      }

      // GPU execution epilog
      inline void stream_gpu_finalize(ParallelExecutionContext* pec, ParallelExecutionStream* pes) const override final
      {
        if constexpr ( GPUSupport )
        {
          if constexpr ( functor_has_gpu_epilog_stream ) { m_func( block_parallel_for_gpu_epilog_t{} , pes ); }
          else if constexpr ( functor_has_epilog_stream ) { m_func( block_parallel_for_epilog_t{} , pes ); }

          if ( functor_has_gpu_epilog || functor_has_epilog || ! pec->m_execution_end_callback.is_null() )
          {
            ONIKA_CU_CHECK_ERRORS( ONIKA_CU_STREAM_ADD_CALLBACK( pes->m_cu_stream, pec_execute_gpu_epilog_cb, pec ) );
          }
#         ifdef ONIKA_ENABLE_KERNEL_DEBUG_INFO
          ONIKA_CU_STREAM_HOST_FUNC( pes->m_cu_stream , dmesg_end_gpu , pec );
#         endif
        }
        else { fatal_error() << "called stream_gpu_finalize with no GPU support" << std::endl; }
      }

      inline void execute_gpu_epilog(const ParallelExecutionContext* pec) const override final
      {
        if constexpr ( functor_has_gpu_epilog ) { m_func( block_parallel_for_gpu_epilog_t{} ); }
        else if constexpr ( functor_has_epilog ) { m_func( block_parallel_for_epilog_t{} ); }
        pec->m_execution_end_callback.execute();
      }

      // ================ CPU OpenMP execution interface ======================
      inline void execute_prolog( ParallelExecutionContext* pec, ParallelExecutionStream* pes ) const override final
      {
#       ifdef ONIKA_ENABLE_KERNEL_DEBUG_INFO
        dmesg_exec_omp(pec);
#       endif
        if constexpr (functor_has_cpu_prolog) { m_func( block_parallel_for_cpu_prolog_t{} ); }
        else if constexpr (functor_has_prolog) { m_func( block_parallel_for_prolog_t{} ); }
        else if constexpr (functor_has_prolog_stream) { m_func( block_parallel_for_prolog_t{} , pes ); }
      }

      inline void execute_omp_parallel_region( ParallelExecutionContext* pec, ParallelExecutionStream* pes ) const override final
      {
        static_assert( FuncParamDim>=1 && FuncParamDim<=3 , "OpenMP backend only support 1D, 2D and 3D parallel execution spaces" );

        pes->m_omp_execution_count.fetch_add(1);

        const auto * __restrict__ idx = m_parallel_space.m_elements.data();

#       ifdef ONIKA_OMP_NUM_THREADS_WORKAROUND
        omp_set_num_threads( omp_get_max_threads() );
#       endif

        const auto T0 = std::chrono::high_resolution_clock::now();
        execute_prolog( pec , pes );

        if constexpr ( functor_is_single_task )
        {
          m_func( block_parallel_for_single_task_t{} );
        }
        else if constexpr ( ND == 1 )
        {
#         pragma omp parallel
          {
            switch( pec->m_omp_sched )
            {
              case OMP_SCHED_DYNAMIC :
#               pragma omp for schedule(dynamic)
                for(ssize_t i=m_parallel_space.m_start[0];i<m_parallel_space.m_end[0];i++)
                {
                  if constexpr ( ElemND==0 ) m_func( i );
                  if constexpr ( ElemND>=1 ) m_func( idx[i] );
                }
                break;
              case OMP_SCHED_GUIDED :
#               pragma omp for schedule(guided)
                for(ssize_t i=m_parallel_space.m_start[0];i<m_parallel_space.m_end[0];i++)
                {
                  if constexpr ( ElemND==0 ) m_func( i );
                  if constexpr ( ElemND>=1 ) m_func( idx[i] );
                }
                break;
              case OMP_SCHED_STATIC :
#               pragma omp for schedule(static)
                for(ssize_t i=m_parallel_space.m_start[0];i<m_parallel_space.m_end[0];i++)
                {
                  if constexpr ( ElemND==0 ) m_func( i );
                  if constexpr ( ElemND>=1 ) m_func( idx[i] );
                }
                break;
            }
          }
        }
        else if constexpr ( ND == 2 )
        {
          static_assert( ElemND == 0 , "element indices must be 1D" );
#         pragma omp parallel
          {
            switch( pec->m_omp_sched )
            {
              case OMP_SCHED_DYNAMIC :
#               pragma omp for collapse(2) schedule(dynamic)
                for(ssize_t j=m_parallel_space.m_start[1];j<m_parallel_space.m_end[1];j++)
                for(ssize_t i=m_parallel_space.m_start[0];i<m_parallel_space.m_end[0];i++)
                { m_func( onikaInt3_t{i,j,0} ); }
                break;
              case OMP_SCHED_GUIDED :
#               pragma omp for collapse(2) schedule(guided)
                for(ssize_t j=m_parallel_space.m_start[1];j<m_parallel_space.m_end[1];j++)
                for(ssize_t i=m_parallel_space.m_start[0];i<m_parallel_space.m_end[0];i++)
                { m_func( onikaInt3_t{i,j,0} ); }
                break;
              case OMP_SCHED_STATIC :
#               pragma omp for collapse(2) schedule(static)
                for(ssize_t j=m_parallel_space.m_start[1];j<m_parallel_space.m_end[1];j++)
                for(ssize_t i=m_parallel_space.m_start[0];i<m_parallel_space.m_end[0];i++)
                { m_func( onikaInt3_t{i,j,0} ); }
                break;
            }
          }
        }
        else if constexpr ( ND == 3 )
        {
          static_assert( ElemND == 0 , "element indices must be 1D" );
#         pragma omp parallel
          {
            switch( pec->m_omp_sched )
            {
              case OMP_SCHED_DYNAMIC :
#               pragma omp for collapse(3) schedule(dynamic)
                for(ssize_t k=m_parallel_space.m_start[2];k<m_parallel_space.m_end[2];k++)
                for(ssize_t j=m_parallel_space.m_start[1];j<m_parallel_space.m_end[1];j++)
                for(ssize_t i=m_parallel_space.m_start[0];i<m_parallel_space.m_end[0];i++)
                { m_func( onikaInt3_t{i,j,k} ); }
                break;
              case OMP_SCHED_GUIDED :
#               pragma omp for collapse(3) schedule(guided)
                for(ssize_t k=m_parallel_space.m_start[2];k<m_parallel_space.m_end[2];k++)
                for(ssize_t j=m_parallel_space.m_start[1];j<m_parallel_space.m_end[1];j++)
                for(ssize_t i=m_parallel_space.m_start[0];i<m_parallel_space.m_end[0];i++)
                { m_func( onikaInt3_t{i,j,k} ); }
                break;
              case OMP_SCHED_STATIC :
#               pragma omp for collapse(3) schedule(static)
                for(ssize_t k=m_parallel_space.m_start[2];k<m_parallel_space.m_end[2];k++)
                for(ssize_t j=m_parallel_space.m_start[1];j<m_parallel_space.m_end[1];j++)
                for(ssize_t i=m_parallel_space.m_start[0];i<m_parallel_space.m_end[0];i++)
                { m_func( onikaInt3_t{i,j,k} ); }
                break;
            }
          }
        }
        else
        {
          fatal_error() << "Unsuported parallel execution space dimensionality "<<FuncParamDim<<std::endl;
        }

        execute_epilog( pec , pes );
        pec->m_total_cpu_execution_time = ( std::chrono::high_resolution_clock::now() - T0 ).count() / 1000000.0;
        pes->m_omp_execution_count.fetch_sub(1);
      }

      static inline void execute_omp_inner_taskloop( const BlockParallelForHostAdapter* self, ParallelExecutionContext* pec, ParallelExecutionStream* pes, unsigned int ntasks )
      {
        const auto & ps = self->m_parallel_space;
        const auto & func = self->m_func;

        unsigned long long N = ps.m_end[0] - ps.m_start[0];
        if constexpr (ND>=2) N *= ps.m_end[1] - ps.m_start[1];
        if constexpr (ND>=3) N *= ps.m_end[2] - ps.m_start[2];

        const auto T0 = std::chrono::high_resolution_clock::now();
        self->execute_prolog( pec , pes );

        if( N > 0 )
        {
          // implicit taskgroup ensures taskloop has completed before enclosing task ends
          // all referenced variables can be shared because of implicit enclosing taskgroup
          if constexpr ( functor_is_single_task )
          {
            func( block_parallel_for_single_task_t{} );
          }
          else if constexpr ( ND==1 )
          {
#           pragma omp taskloop default(none) shared(ps,func,ntasks) num_tasks(ntasks)
            for(ssize_t i=ps.m_start[0] ; i<ps.m_end[0] ; i++ )
            {
              if constexpr ( ElemND==0 ) func( i );
              if constexpr ( ElemND>=1 ) func( ps.m_elements[i] );
            }
          }
          else if constexpr ( ND==2 )
          {
            static_assert( ElemND == 0 , "element indices must be 1D" );
#           pragma omp taskloop collapse(2) default(none) shared(ps,func,ntasks) num_tasks(ntasks)
            for(ssize_t j=ps.m_start[1];j<ps.m_end[1];j++)
            for(ssize_t i=ps.m_start[0];i<ps.m_end[0];i++)
            {
              func( onikaInt3_t{i,j,0} );
            }
          }
          else if constexpr ( ND==3 )
          {
            static_assert( ElemND == 0 , "element indices must be 1D" );
#           pragma omp taskloop collapse(3) default(none) shared(ps,func,ntasks) num_tasks(ntasks)
            for(ssize_t k=ps.m_start[2];k<ps.m_end[2];k++)
            for(ssize_t j=ps.m_start[1];j<ps.m_end[1];j++)
            for(ssize_t i=ps.m_start[0];i<ps.m_end[0];i++)
            {
              func( onikaInt3_t{i,j,k} );
            }
          }
          else
          {
            fatal_error() << "Unsuported parallel execution space dimensionality "<<FuncParamDim<<std::endl;
          }
        }

        // here all tasks of taskloop have completed, since notaskgroup clause is _NOT_ specified
        self->execute_epilog( pec , pes );
        pec->m_total_cpu_execution_time = ( std::chrono::high_resolution_clock::now() - T0 ).count() / 1000000.0;
      }

      static inline void execute_omp_inner_taskloop_cb( void* userData )
      {
        ExecOpenMPTaskCallbackInfo * cb_info = reinterpret_cast<ExecOpenMPTaskCallbackInfo*>(userData);

        //printf("Stream sync task waiting for task ready signal ...\n");

        // first we trigger execution of OpenMP task
        if( cb_info != nullptr )
        {
          std::unique_lock<std::mutex> lk(cb_info->m_mutex);
          cb_info->m_task_start = true;
          lk.unlock();
          cb_info->m_cv.notify_one();
        }
        
        //printf("Stream sync task unlocked, waiting for it to finish ...\n");
        
        // then we wait until it finishes and unlock this
        if( cb_info != nullptr )
        {
          std::unique_lock<std::mutex> lk(cb_info->m_mutex);
          cb_info->m_cv.wait( lk , [cb_info]{ return cb_info->m_task_done; } );
          cb_info->~ExecOpenMPTaskCallbackInfo();
        }

        //printf("Stream sync task terminated\n");
      }

      inline void execute_omp_tasks( ParallelExecutionContext* pec, ParallelExecutionStream* pes, unsigned int ntasks ) const override final
      {
        pes->m_omp_execution_count.fetch_add(1);

        const auto * self = this;

#       ifdef ONIKA_ENABLE_KERNEL_DEBUG_INFO
        dmesg_sched_omp(pec);
#       endif

        ExecOpenMPTaskCallbackInfo * cb_info = nullptr;
        // if a Cuda stream is available, we'll use it to serialize OpenMP tasks based parallel operations,
        // such that they will be also serialized with Cuda kernel executions throughout the stream
        if( pes->m_cuda_ctx != nullptr )
        {
          if( pec->m_host_scratch.available_data_bytes() < sizeof(ExecOpenMPTaskCallbackInfo) )
          {
            fatal_error() << "Internal error: not enough functor scratch space left to chain OpenMP task to CU stream" << std::endl;
          }
          
          // enqueue a host function (execute_omp_inner_taskloop_cb) in cuda stream
          // which execution calls unleash OpenMP task execution so that it triggers completion of previously scheduled empty task,
          // which in turn unlock real parallel OpenMP taskloop through depend clause
          cb_info = new(pec->m_host_scratch.alloc_functor_data(sizeof(ExecOpenMPTaskCallbackInfo))) ExecOpenMPTaskCallbackInfo{};
          cb_info->m_task_start = ( ONIKA_CU_STREAM_QUERY( pes->m_cu_stream ) == onikaSuccess );
          cb_info->m_task_done = false;
          // a failed launch would leave the OpenMP task below waiting forever for m_task_start
          ONIKA_CU_CHECK_ERRORS( ONIKA_CU_STREAM_HOST_FUNC( pes->m_cu_stream , execute_omp_inner_taskloop_cb , cb_info ) );
        }

        // if OpenMP only, parallel operation serialization feature is emulated
        // via an encapsulating task which declares an in/out dependency on the Onika stream object

        // encloses a taskgroup inside a task, so that we can wait for a single task which itself waits for the completion of the whole taskloop
        // referenced variables must be privately copied, because the task may run after this function ends
#       pragma omp task default(none) firstprivate(self,pec,pes,ntasks,cb_info) depend(inout:pes[0])
        {
          if( cb_info != nullptr )
          {
            //printf("OpenMP task wait task start signal\n");
            std::unique_lock<std::mutex> lk(cb_info->m_mutex);
            while( ! cb_info->m_task_start )
            {
              lk.unlock();
              {
#               pragma omp taskyield // OpenMP scheduler friendly
              }
              lk.lock();
              if( ! cb_info->m_task_start ) cb_info->m_cv.wait(lk);
            }
          }
          
          //printf("OpenMP task start\n");
          
          execute_omp_inner_taskloop(self,pec,pes,ntasks);
          
          //printf("OpenMP task done\n");
          if( cb_info != nullptr )
          {
            std::unique_lock<std::mutex> lk(cb_info->m_mutex);
            cb_info->m_task_done = true;
            lk.unlock();
            cb_info->m_cv.notify_one();
          }
 
          // finally, notify that one less OpenMP task is executing
          pes->m_omp_execution_count.fetch_sub(1);
        } // end of encapsulating task

      }

      inline void execute_epilog( ParallelExecutionContext* pec, ParallelExecutionStream* pes ) const override final
      {
        if constexpr (functor_has_cpu_epilog) { m_func( block_parallel_for_cpu_epilog_t{} ); }
        else if constexpr (functor_has_epilog) { m_func( block_parallel_for_epilog_t{} ); }
        else if constexpr (functor_has_epilog_stream) { m_func( block_parallel_for_epilog_t{} , pes ); }
        pec->m_execution_end_callback.execute();
#       ifdef ONIKA_ENABLE_KERNEL_DEBUG_INFO
        dmesg_end_omp(pec);
#       endif
      }

      inline ~BlockParallelForHostAdapter() override {}
    };


  }
}

