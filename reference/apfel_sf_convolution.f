*     Explicit synthetic-array observer of APFEL's native double convolution.
*     One internal five-point grid, no PDF set or generated DIS operators.
      program observe_apfel_sf_convolution
      implicit none
      include "grid.h"
      include "coeffhqmellin.h"
      include "DISOperators.h"
      include "fph.h"
      include "StructureFunctions.h"
      double precision physical(-6:6,0:nint_max)
      double precision evolved(0:13,0:nint_max)
      double precision restored(-6:6,0:nint_max)
      double precision v(3),values(60)
      integer ios,tag,a,p,h,k,i
      call EnableWelcomeMessage(.false.)
      call SetNumberOfGrids(1)
      call SetGridParameters(1,4,3,0.2d0)
      call initParameters
      call EnableTargetMassCorrections(.false.)
      igrid=1
      call initGrid
      if(nin(1).ne.4.or.IsExt(1)) stop 2
      do
         read(*,*,iostat=ios) tag
         if(ios.lt.0) exit
         if(ios.ne.0) stop 3
         do a=0,4
            read(*,*) (physical(p,a),p=-6,6)
            evolved(0,a)=0d0
         enddo
         call PDFphys2evQCD(physical,evolved)
         call PDFevQCD2phys(evolved,restored)
         do a=0,4
            fgamma(1,a)=0d0
            do p=-6,6
               fph(1,p,a)=restored(p,a)
            enddo
         enddo
         do a=0,4
            do h=3,6
               do p=0,13
                  read(*,*) v
                  OpF2(1,h,p,0,a)=v(1)
                  OpFL(1,h,p,0,a)=v(2)
                  OpF3(1,h,p,0,a)=v(3)
               enddo
            enddo
         enddo
         call ConvolutePDFsWithDISOperators
         k=0
         do a=0,4
            do h=3,6
               k=k+1
               values(k)=F2(h,1,a)
               k=k+1
               values(k)=FL(h,1,a)
               k=k+1
               values(k)=F3(h,1,a)
            enddo
         enddo
         if(k.ne.60) stop 4
         write(*,'(A,59(ES24.16,A),ES24.16,A)') '[',
     1      (values(i),',',i=1,59),values(60),']'
*        The native convolution leaves igrid=ngrid+1 after its loop.
         igrid=1
      enddo
      end
