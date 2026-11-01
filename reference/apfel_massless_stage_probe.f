*     Development-only observation of linked APFEL COMMON storage.
*     No layout/source change. Regenerated equal-scale rotations are labelled
*     separately from the actual final PDFs retained by the native call.
      subroutine apfel_massless_stage_probe(q2,x)
      implicit none
      include "grid.h"
      include "f0ph.h"
      include "fph.h"
      include "DISOperators.h"
      include "StructureFunctions.h"
      double precision q2,x,w_int_gen
      double precision ev0(0:13,0:nint_max)
      double precision restored(-6:6,0:nint_max)
      double precision actual(-6:6,0:nint_max)
      double precision evfinal(0:13,0:nint_max)
      double precision v(60),uncut(4),weight
      integer g,a,p,h,k,saved
      saved=igrid
      do g=1,ngrid
         igrid=g
         call initPDFs(q2)
         call PDFphys2evQCD(f0ph,ev0)
         call PDFevQCD2phys(ev0,restored)
         do a=0,nin(g)
            ev0(0,a)=f0lep(0,a)
            do p=-6,6
               actual(p,a)=fph(g,p,a)
            enddo
         enddo
         call PDFphys2evQCD(actual,evfinal)
         do a=0,nin(g)
            evfinal(0,a)=fgamma(g,a)
            v(1)=xg(g,a)
            v(2)=nin(g)
            v(3)=inter_degree(g)
            v(4)=TransitionPoint(g)
            call apfel_probe_row('grid',g,a,v,4)
            call apfel_probe_row('initial',g,a,f0ph(-6,a),13)
            call apfel_probe_row('ev0',g,a,ev0(0,a),14)
            call apfel_probe_row('restored',g,a,restored(-6,a),13)
            call apfel_probe_row('actual',g,a,actual(-6,a),13)
            call apfel_probe_row('evfinal',g,a,evfinal(0,a),14)
            k=0
            do h=3,6
               do p=0,13
                  k=k+1
                  v(k)=dble(OpF3(g,h,p,0,a))
               enddo
            enddo
            call apfel_probe_row('opF3',g,a,v,56)
            do h=3,6
               v(h-2)=F3(h,g,a)
            enddo
            call apfel_probe_row('subgridF3',g,a,v,4)
         enddo
      enddo
      do h=1,4
         uncut(h)=0d0
      enddo
      do a=0,nin(0)
         weight=w_int_gen(inter_degree(0),a,x)
         v(1)=xg(0,a)
         v(2)=weight
         do h=3,6
            v(h)=F3(h,0,a)
            uncut(h-2)=uncut(h-2)+weight*F3(h,0,a)
         enddo
         call apfel_probe_row('joinedF3',0,a,v,6)
      enddo
      call apfel_probe_row('uncutF3',0,0,uncut,4)
      igrid=saved
      flush(6)
      end

      subroutine apfel_probe_row(label,g,a,v,n)
      implicit none
      character*(*) label
      integer g,a,n,i
      double precision v(*)
      write(*,'(A,A,A,I0,A,I0,A)',advance='no')
     1 '{"stage":"',label,'","grid":',g,',"node":',a,
     2 ',"values":['
      do i=1,n
         if(i.gt.1) write(*,'(A)',advance='no') ','
         write(*,'(ES24.16)',advance='no') v(i)
      enddo
      write(*,'(A)') ']}'
      end
