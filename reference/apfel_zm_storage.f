*     Fresh-process observer of literal default-real massless NLO SC tables.
*     Terminal first-row slots are read without invoking RSL there, matching
*     the native initializer's 0..nin-1 range. No SF/operator qualification.
      program observe_apfel_zm_storage
      implicit none
      include "grid.h"
      include "lock.h"
      include "coeffhqmellin.h"
      include "integralsDIS.h"
      character*80 arg
      double precision input_x,values(96)
      integer g,alpha,ios,nf,channel,order,index,i
      call get_command_argument(1,arg)
      read(arg,*) input_x
      if(input_x.le.0d0.or.input_x.ge.0.1d0) stop 2
      call EnableWelcomeMessage(.false.)
      call SetNumberOfGrids(3)
      call SetGridParameters(1,90,3,input_x)
      call SetGridParameters(2,50,5,0.1d0)
      call SetGridParameters(3,40,5,0.8d0)
      call SetPerturbativeOrder(1)
      call SetMassScheme("ZM-VFNS")
      call initParameters
      call initParametersDIS
      if(ngrid.ne.3.or..not.lock) stop 5
      do g=1,ngrid
         igrid=g
         call initGrid
      enddo
      write(*,'(A,3(I0,A),I0,A)') '{"nin":[',nin(0),',',
     1 nin(1),',',nin(2),',',nin(3),'],"locked":true}'
      do
         read(*,*,iostat=ios) g,alpha
         if(ios.lt.0) exit
         if(ios.ne.0) stop 9
         if(g.lt.1.or.g.gt.3) stop 10
         if(alpha.lt.0.or.alpha.gt.nin(g)) stop 11
         igrid=g
         if(alpha.lt.nin(g)) call RSLintegralsDIS(0,alpha)
         index=0
         do nf=3,6
            do channel=1,4
               do order=0,1
                  index=index+1
                  values(index)=SC2zm(g,nf,channel,order,0,alpha)
                  index=index+1
                  values(index)=SCLzm(g,nf,channel,order,0,alpha)
                  index=index+1
                  values(index)=SC3zm(g,nf,channel,order,0,alpha)
               enddo
            enddo
         enddo
         if(index.ne.96) stop 12
         write(*,'(A,95(ES24.16,A),ES24.16,A)') '[',
     1      (values(i),',',i=1,95),values(96),']'
      enddo
      end
