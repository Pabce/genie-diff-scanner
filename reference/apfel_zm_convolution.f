*     Development observer of unrounded R/S/L construction ingredients.
*     This does not export the single-precision SC or Op tables.
      program observe_apfel_zm_convolution
      implicit none
      include "grid.h"
      include "lock.h"
      include "wrapDIS.h"
      character*80 arg
      double precision input_x,accuracy,a,b,fl,values(5),dgauss
      double precision integrandsDISzm,C2NS1C,C3NS1C
      integer g,alpha,bound,ios,i
      external dgauss,integrandsDISzm,C2NS1C,C3NS1C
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
      write(*,'(A,3(I0,A),I0,A)') '{"nin":[',nin(0),',',
     1 nin(1),',',nin(2),',',nin(3),'],"locked":true}'
      wnf=3
      wipt=1
      wbeta=0
      do
         read(*,*,iostat=ios) g,alpha,accuracy
         if(ios.lt.0) exit
         if(ios.ne.0) stop 9
         if(g.lt.1.or.g.gt.3) stop 10
         if(alpha.lt.0.or.alpha.ge.nin(g)) stop 11
         if(accuracy.le.0d0) stop 12
         igrid=g
         walpha=alpha
         bound=max(alpha-inter_degree(g),0)
         a=max(xg(g,0),xg(g,0)/xg(g,alpha+1))
         b=min(1d0,xg(g,0)/xg(g,bound))
         fl=0d0
         if(alpha.eq.0) fl=1d0
         sf=1
         k=3
         values(1)=dgauss(integrandsDISzm,a,b,accuracy)+C2NS1C(a)*fl
         k=1
         values(2)=dgauss(integrandsDISzm,a,b,accuracy)
         sf=2
         k=3
         values(3)=dgauss(integrandsDISzm,a,b,accuracy)
         k=1
         values(4)=dgauss(integrandsDISzm,a,b,accuracy)
         sf=3
         k=3
         values(5)=dgauss(integrandsDISzm,a,b,accuracy)+C3NS1C(a)*fl
         write(*,'(A,4(ES24.16,A),ES24.16,A)') '[',
     1      (values(i),',',i=1,4),values(5),']'
      enddo
      end
