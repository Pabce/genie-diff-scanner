*     Development observer; unchanged APFEL internal and joined bases.
      program observe_apfel_interpolants
      implicit none
      include "grid.h"
      include "lock.h"
      character*80 arg
      double precision input_x,x,value,w_int,w_int_gen,xGrid
      integer j,g,beta,nIntervals,ios
      external xGrid,nIntervals,w_int,w_int_gen
      call get_command_argument(1,arg)
      read(arg,*) input_x
      if(input_x.le.0d0.or.input_x.ge.0.1d0) stop 2
      call EnableWelcomeMessage(.false.)
      call SetNumberOfGrids(3)
      call SetGridParameters(1,90,3,input_x)
      call SetGridParameters(2,50,5,0.1d0)
      call SetGridParameters(3,40,5,0.8d0)
      if(ngrid.ne.3) stop 6
      call initParameters
      if(.not.lock) stop 5
      do g=1,ngrid
         igrid=g
         call initGrid
      enddo
      if(nin(0).le.0.or.nin(1).ne.90) stop 8
      if(nIntervals().ne.nin(0)) stop 3
      do j=0,nin(0)
         if(xGrid(j).ne.xg(0,j)) stop 4
      enddo
      write(*,'(A,3(I0,A),I0,A)') '{"nin":[',nin(0),',',
     1 nin(1),',',nin(2),',',nin(3),'],"locked":true}'
      do
         read(*,*,iostat=ios) g,beta,x
         if(ios.lt.0) exit
         if(ios.ne.0) stop 9
         if(g.lt.0.or.g.gt.3) stop 10
         if(beta.lt.0.or.beta.gt.nin(g)) stop 11
         if(g.eq.0)then
            value=w_int_gen(inter_degree(0),beta,x)
         else
            igrid=g
            value=w_int(inter_degree(g),beta,x)
         endif
         write(*,'(ES24.16)') value
      enddo
      end
