*     Explicit dependency-injection observer of unchanged APFEL3.1.1
*     ComputeDISOperators. Five supplied NLO columns are assigned to the
*     native SC real arrays; individual h=3..6 Op entries are exported.
*     No PDF evolution, summed h7, or structure functions are evaluated.
      program observe_apfel_zm_operators
      implicit none
      include "grid.h"
      include "coeffhqmellin.h"
      include "integralsDIS.h"
      include "DISOperators.h"
      include "m2th.h"
      character*1024 input,output
      integer nrow,nf_expected,icurrent,itarget,isign
      integer b,inf,k,order,ios,p,h,i,nf_actual
      double precision q2,alpha,s,mw,mz,rho,angle
      double precision ckm(9),provided(5),observed(5),v(168),lo
      logical exists
      call get_command_argument(1,input)
      call get_command_argument(2,output)
      inquire(file=trim(output),exist=exists)
      if(exists) stop 2
      open(10,file=trim(input),status='old',action='read')
      read(10,*,iostat=ios) nrow,nf_expected,icurrent,itarget,isign,
     1 q2,alpha,s,mw,mz,rho,ckm
      if(ios.ne.0.or.nrow.lt.5.or.nrow.gt.33) stop 3
      if(nf_expected.lt.3.or.nf_expected.gt.6) stop 4
      if(icurrent.lt.0.or.icurrent.gt.1) stop 5
      if(itarget.lt.0.or.itarget.gt.1) stop 6
      if(abs(isign).ne.1.or.q2.le.0d0.or.alpha.lt.0d0) stop 7
      if(rho.eq.-1d0.or.mz.le.0d0.or.mw.le.0d0) stop 8
      angle=s
      if(rho.ne.0d0) angle=1d0-mw*mw/mz/mz/(1d0+rho)
      if(angle.le.0d0.or.angle.ge.1d0) stop 9
      call EnableWelcomeMessage(.false.)
      call SetMassScheme("ZM-VFNS")
      call SetPoleMasses(1.3d0,4.5d0,4.6d0)
      call SetQLimits(0.1d0,1000d0)
      call SetNumberOfGrids(1)
      call SetGridParameters(1,nrow-1,3,0.01d0)
      call SetPerturbativeOrder(1)
      call SetAlphaQCDRef(alpha,dsqrt(q2))
      call SetSin2ThetaW(angle)
      call SetWMass(mw)
      call SetZMass(mz)
      call SetCKM(ckm(1),ckm(2),ckm(3),ckm(4),ckm(5),
     1 ckm(6),ckm(7),ckm(8),ckm(9))
      if(icurrent.eq.1) then
         call SetProcessDIS("CC")
      else
         call SetProcessDIS("NC")
      endif
      if(itarget.eq.1) then
         call SetTargetDIS("proton")
      else
         call SetTargetDIS("neutron")
      endif
      if(isign.eq.1) then
         call SetProjectileDIS("neutrino")
      else
         call SetProjectileDIS("antineutrino")
      endif
      call InitializeAPFEL_DIS
      if(ngrid.ne.1.or.nin(1).ne.nrow-1) stop 10
      call SetAlphaQCDRef(alpha,dsqrt(q2))
      nf_actual=3
      if(q2.ge.m2th(4)) nf_actual=4
      if(q2.ge.m2th(5)) nf_actual=5
      if(q2.ge.m2th(6)) nf_actual=6
      if(nf_actual.ne.nf_expected) stop 11
      open(11,file=trim(output),status='new',action='write')
      write(11,'(A,I0,A,I0,A,ES24.16,A)')
     1 '{"profile":"injected_SC5_native_component_operators",'//
     2 '"nf":',nf_actual,',"rows":',nrow,',"angle":',angle,'}'
      do b=0,nrow-1
         read(10,*,iostat=ios) provided
         if(ios.ne.0) stop 12
         lo=0d0
         if(b.eq.0) lo=1d0
         do inf=3,6
            do k=1,4
               do order=0,1
                  SC2zm(1,inf,k,order,0,b)=0d0
                  SCLzm(1,inf,k,order,0,b)=0d0
                  SC3zm(1,inf,k,order,0,b)=0d0
               enddo
            enddo
            SC2zm(1,inf,1,1,0,b)=provided(2)
            SCLzm(1,inf,1,1,0,b)=provided(4)
            do k=3,4
               SC2zm(1,inf,k,0,0,b)=lo
               SC3zm(1,inf,k,0,0,b)=lo
               SC2zm(1,inf,k,1,0,b)=provided(1)
               SCLzm(1,inf,k,1,0,b)=provided(3)
               SC3zm(1,inf,k,1,0,b)=provided(5)
            enddo
         enddo
      enddo
      read(10,*,iostat=ios) provided
      if(ios.ge.0) stop 13
      close(10)
      call ComputeDISOperators(dsqrt(q2))
      do b=0,nrow-1
         observed(1)=SC2zm(1,nf_actual,3,1,0,b)
         observed(2)=SC2zm(1,nf_actual,1,1,0,b)
         observed(3)=SCLzm(1,nf_actual,3,1,0,b)
         observed(4)=SCLzm(1,nf_actual,1,1,0,b)
         observed(5)=SC3zm(1,nf_actual,3,1,0,b)
         i=0
         do h=3,6
            do p=0,13
               i=i+1
               v(i)=OpF2(1,h,p,0,b)
               i=i+1
               v(i)=OpFL(1,h,p,0,b)
               i=i+1
               v(i)=OpF3(1,h,p,0,b)
            enddo
         enddo
         if(i.ne.168) stop 14
         write(11,'(A,I0,A,4(ES24.16,A),ES24.16,A,
     1       167(ES24.16,A),ES24.16,A)') '{"displacement":',b,
     2       ',"coefficients":[',(observed(i),',',i=1,4),
     3       observed(5),'],"operators":[',(v(i),',',i=1,167),
     4       v(168),']}'
      enddo
      close(11)
      write(*,'(A,I0,A,I0)') 'Operator rows ',nrow,
     1 ', actual nf ',nf_actual
      end
