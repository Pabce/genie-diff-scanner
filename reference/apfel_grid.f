*     Development observer of unchanged APFEL3.1.1 initGrid, no evolution.
      program observe_apfel_grid
      implicit none
      include "grid.h"
      include "lock.h"
      character*80 arg
      double precision input_x,xGrid
      integer j,g,nIntervals
      external xGrid,nIntervals
      call get_command_argument(1,arg)
      read(arg,*) input_x
      if(input_x.le.0d0.or.input_x.ge.0.1d0) stop 2
      call EnableWelcomeMessage(.false.)
      call SetNumberOfGrids(3)
      call SetGridParameters(1,90,3,input_x)
      call SetGridParameters(2,50,5,0.1d0)
      call SetGridParameters(3,40,5,0.8d0)
      if(ngrid.ne.3) stop 6
      if(nin(1).ne.90.or.nin(2).ne.50.or.nin(3).ne.40)
     1 stop 7
      call initParameters
      if(.not.lock) stop 5
      do g=1,ngrid
         igrid=g
         call initGrid
      enddo
*     Check that this observer sees the library's own COMMON storage.
      if(nin(0).le.0.or.nin(1).ne.90) stop 8
      if(nIntervals().ne.nin(0)) stop 3
      do j=0,nin(0)
         if(xGrid(j).ne.xg(0,j)) stop 4
      enddo
      if(.not.lock) stop 5
      write(*,'(A,3(I0,A),I0,A)') '{"nin":[',nin(0),',',
     1 nin(1),',',nin(2),',',nin(3),'],"locked":true}'
      do g=0,ngrid
         do j=0,nin(g)+inter_degree(g)
            write(*,'(A,I0,A,I0,A,ES24.16,A)') '[',g,',',j,',',
     1           xg(g,j),']'
         enddo
      enddo
      end
