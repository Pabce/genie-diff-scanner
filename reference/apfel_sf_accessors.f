*     Native component accessors over explicit supplied joined SF arrays.
*     No PDF selection, operator generation or structure-function evolution.
      program observe_apfel_sf_accessors
      implicit none
      include "grid.h"
      include "StructureFunctions.h"
      character*80 arg
      double precision input_x,x,table(12),values(16)
      double precision F2light,F2charm,F2bottom,F2top,F2total
      double precision FLlight,FLcharm,FLbottom,FLtop,FLtotal
      double precision F3light,F3charm,F3bottom,F3top,F3total
      integer g,a,h,i,k,nq,j
      call get_command_argument(1,arg)
      read(arg,*) input_x
      if(input_x.le.0d0.or.input_x.ge.0.1d0) stop 2
      call EnableWelcomeMessage(.false.)
      call SetNumberOfGrids(3)
      call SetGridParameters(1,90,3,input_x)
      call SetGridParameters(2,50,5,0.1d0)
      call SetGridParameters(3,40,5,0.8d0)
      call initParameters
      call EnableTargetMassCorrections(.false.)
      do g=1,3
         igrid=g
         call initGrid
      enddo
      read(*,*) nq
      do a=0,nin(0)
         read(*,*) table
         k=0
         do h=3,6
            k=k+1
            F2(h,0,a)=table(k)
            k=k+1
            FL(h,0,a)=table(k)
            k=k+1
            F3(h,0,a)=table(k)
         enddo
      enddo
      write(*,'(A,3(I0,A),I0,A)') '{"nin":[',nin(0),',',
     1 nin(1),',',nin(2),',',nin(3),']}'
      do j=1,nq
         read(*,*) x
         values(2)=F2light(x)
         values(3)=FLlight(x)
         values(4)=F3light(x)
         values(5)=F2charm(x)
         values(6)=FLcharm(x)
         values(7)=F3charm(x)
         values(8)=F2bottom(x)
         values(9)=FLbottom(x)
         values(10)=F3bottom(x)
         values(11)=F2top(x)
         values(12)=FLtop(x)
         values(13)=F3top(x)
         values(14)=F2total(x)
         values(15)=FLtotal(x)
         values(16)=F3total(x)
         values(1)=x
         write(*,'(A,15(ES24.16,A),ES24.16,A)') '[',
     1      (values(i),',',i=1,15),values(16),']'
      enddo
      end
