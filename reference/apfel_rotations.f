*     Development observer of unchanged native QCD rotation helpers.
      program observe_apfel_rotations
      implicit none
      include "grid.h"
      double precision physical(-6:6,0:nint_max)
      double precision evolved(0:13,0:nint_max)
      double precision restored(-6:6,0:nint_max)
      double precision final(0:13,0:nint_max),values(41)
      integer ios,i,k
      igrid=1
      nin(1)=0
      do
         read(*,*,iostat=ios) (physical(i,0),i=-6,6)
         if(ios.lt.0) exit
         if(ios.ne.0) stop 2
         evolved(0,0)=0d0
         final(0,0)=0d0
         call PDFphys2evQCD(physical,evolved)
         call PDFevQCD2phys(evolved,restored)
         call PDFphys2evQCD(restored,final)
         k=0
         do i=0,13
            k=k+1
            values(k)=evolved(i,0)
         enddo
         do i=-6,6
            k=k+1
            values(k)=restored(i,0)
         enddo
         do i=0,13
            k=k+1
            values(k)=final(i,0)
         enddo
         if(k.ne.41) stop 3
         write(*,'(A,40(ES24.16,A),ES24.16,A)') '[',
     1      (values(i),',',i=1,40),values(41),']'
      enddo
      end
