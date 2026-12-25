"""MPAS-A v8.4.2's cloud, potential-vorticity and sounding diagnostics as one library, for tests/test_mpasdiag_v842.py.

usage: python diagnostics_replay.py MPAS_TREE FOLDER, then make -C FOLDER reference.so
       (tools/hx11_referee/build_columns.sh runs both)

The numerical statements are the pinned source's own; pool reads become explicit array arguments and the halo
exchange a single-domain stub.  source-windows.json names every line range taken and its sum.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re


def generate(source_root: Path, destination: Path):
    directory=source_root/"src/core_atmosphere/diagnostics"
    pv=(directory/"mpas_pv_diagnostics.F").read_text()
    snd=(directory/"mpas_soundings.F").read_text()
    cld=(directory/"mpas_cloud_diagnostics.F").read_text()
    destination.mkdir(parents=True,exist_ok=True)
    windows=[]

    def extract(text, name, file):
        lines=text.splitlines(keepends=True)
        start=next(i for i,line in enumerate(lines) if re.search(r"(?:function|subroutine)\s+"+name+r"\(",line,re.I) and not line.lstrip().startswith("!"))
        end=next(i for i in range(start,len(lines)) if re.search(r"end\s+(?:function|subroutine)\s+"+name+r"\b",lines[i],re.I))
        body="".join(lines[start:end+1])
        windows.append(dict(file=file,first=start+1,last=end+1,sha256=hashlib.sha256(body.encode()).hexdigest()))
        return body

    pv_names=("dotProduct","elementIndexInArray","formErtelPV","local2FullVorticity",
        "calc_verticalVorticity_cell","coordinateSystem_cell","fluxSign","calc_heightCellCenter",
        "calc_heightVerticalEdge","normalizeVector","calcVolumeCell","calc_horizDeriv_fv",
        "calc_vertDeriv_center","calc_vertDeriv_one","interp_pv","calc_gradxu_cell",
        "calc_grad_cell","calc_vertical_curl")
    bodies=[extract(pv,name,"mpas_pv_diagnostics.F") for name in pv_names]
    bodies += [extract(snd,name,"mpas_soundings.F") for name in ("nearest_cell","sphere_distance","rslf","rsif")]
    for mode,name,begin in (("tropo","floodFill_tropo","allocate(candInTropo"),("strato","floodFill_strato","allocate(candInStrato")):
        raw=extract(pv,name,"mpas_pv_diagnostics.F")
        body=raw[raw.index("      "+begin):]
        body=re.sub(r"^.*call mpas_pool_get_field.*\n", "",body,flags=re.M)
        body=re.sub(r"^.*dminfo =>.*\n", "",body,flags=re.M)
        body=body.replace("call mpas_dmpar_max_int(dminfo, nChanged, global_haloChanged)","global_haloChanged = nChanged")
        body=body.replace("call mpas_dmpar_exch_halo_field(inTropo_f)","continue ! single-domain halo stub")
        body=re.sub(r"end subroutine "+name, "end subroutine replay_"+mode,body,flags=re.I)
        head=f'''subroutine replay_{mode}(nCells,nVertLevels,maxEdges,nEdgesOnCell,cellsOnCell,latCell,ertel_pv,iLev_DT,inTropo,pvuVal,stratoPV) bind(C)
use iso_c_binding
integer(c_int),value :: nCells,nVertLevels,maxEdges
integer(c_int) :: nEdgesOnCell(nCells),cellsOnCell(maxEdges,nCells),iLev_DT(nCells)
integer(c_int) :: inTropo(nVertLevels,nCells+1)
real(c_float) :: latCell(nCells),ertel_pv(nVertLevels,nCells+1)
real(c_float),value :: pvuVal,stratoPV
integer :: iCell,k,nChanged,iNbr,iCellNbr,levInd,global_haloChanged
real(kind=RKIND) :: sgnHemi,sgn
'''
        if mode=="tropo":
            head+="integer,allocatable :: candInTropo(:,:)\n"
        else:
            head+="integer,allocatable :: candInStrato(:,:),inStrato(:,:)\n"
            body=body.replace("end subroutine replay_strato", "inTropo=inStrato\nend subroutine replay_strato")
        bodies.append(head+body)

    cloud_body=cld[cld.index("           do iCell = 1, nCellsSolve"):cld.index("           deallocate(p_in)")]
    cloud_body=cloud_body.replace("nCellsSolve","nc").replace("nVertLevels","nz")
    sound_body=snd[snd.index("                        tmpc = theta_m("):snd.index("                        write(sndUnit,'(f10.2")]
    sound_body=sound_body.replace("stationCells(iStn)","c").replace("scalars(index_qv,k,c)","q(k,c)")
    reconstruction=(source_root/"src/operators/mpas_vector_reconstruction.F").read_text()
    extract(reconstruction,"mpas_reconstruct_2d","mpas_vector_reconstruction.F")
    reconstruct_start=reconstruction.index("subroutine mpas_reconstruct_2d(")
    reconstruct_body=reconstruction[reconstruction.index("    do iCell = 1, nCells",reconstruct_start):
                                    reconstruction.index("    !$acc end parallel",reconstruct_start)]
    wrappers=r'''
subroutine replay_helpers(nc,nz,sz,values,arrays,z,indices,centers,edges) bind(C)
use iso_c_binding
integer(c_int),value :: nc,nz,sz
integer(c_int) :: values(nc),arrays(sz,nc),indices(nc)
real(c_float) :: z(nz+1,nc),centers(nz,nc),edges(nz,nc)
integer :: c,k
do c=1,nc
indices(c)=elementIndexInArray(values(c),arrays(:,c),sz)
do k=1,nz
centers(k,c)=calc_heightCellCenter(c,k,z)
edges(k,c)=calc_heightVerticalEdge(c,mod(c,nc)+1,k,z)
end do
end do
end subroutine

subroutine replay_cloud(nc,nz,pressure_p,pressure_base,cldfrac,cldfrac_low_UPP,cldfrac_mid_UPP,cldfrac_high_UPP,cldfrac_tot_UPP) bind(C)
use iso_c_binding
integer(c_int),value :: nc,nz
real(c_float) :: pressure_p(nz,nc),pressure_base(nz,nc),cldfrac(nz,nc)
real(c_float) :: cldfrac_low_UPP(nc),cldfrac_mid_UPP(nc),cldfrac_high_UPP(nc),cldfrac_tot_UPP(nc)
real(kind=RKIND) :: p_in(nz)
real(kind=RKIND),parameter :: ptop_low=64200.0,ptop_mid=35000.0,ptop_high=15000.0
integer :: iCell,k
'''+cloud_body+r'''
end subroutine replay_cloud

subroutine replay_form_ertel(n,curl,gradient,density,coordinates,out) bind(C)
use iso_c_binding
integer(c_int),value :: n
real(c_float) :: curl(3,n),gradient(3,n),density(n),coordinates(3,3,n),out(n)
integer :: i
do i=1,n
out(i)=formErtelPV(curl(:,i),gradient(:,i),density(i),coordinates(:,1,i),coordinates(:,2,i),coordinates(:,3,i))
end do
end subroutine

subroutine replay_reconstruct(nCells,nVertLevels,maxEdges,nEdges,nEdgesOnCell,edgesOnCell,coeffs_reconstruct,u,uReconstructX,uReconstructY,uReconstructZ) bind(C)
use iso_c_binding
integer(c_int),value :: nCells,nVertLevels,maxEdges,nEdges
integer(c_int) :: nEdgesOnCell(nCells),edgesOnCell(maxEdges,nCells)
real(c_float) :: coeffs_reconstruct(3,maxEdges,nCells),u(nVertLevels,nEdges)
real(c_float) :: uReconstructX(nVertLevels,nCells),uReconstructY(nVertLevels,nCells),uReconstructZ(nVertLevels,nCells)
integer :: iCell,iEdge,i,k
'''+reconstruct_body+r'''
end subroutine

subroutine replay_sounding(ns,nz,nc,cells,owned,theta_m,q,exner,pressure_base,pressure_p,uReconstructZonal,uReconstructMeridional,zgrid,rows) bind(C)
use iso_c_binding
use mpas_constants,only:rvord
integer(c_int),value :: ns,nz,nc
integer(c_int) :: cells(ns),owned(ns)
real(c_float) :: theta_m(nz,nc),q(nz,nc),exner(nz,nc),pressure_base(nz,nc),pressure_p(nz,nc)
real(c_float) :: uReconstructZonal(nz,nc),uReconstructMeridional(nz,nc),zgrid(nz+1,nc),rows(6,nz,ns)
real(kind=RKIND) :: tmpc,tdpc,dir,spd,rh,log_rh,qvs,pres
real(kind=RKIND),parameter :: pi_const=2.0_RKIND*asin(1.0_RKIND)
integer :: iStn,c,k
do iStn=1,ns
if(owned(iStn)==0) cycle
c=cells(iStn)
do k=1,nz
'''+sound_body+r'''
rows(:,k,iStn)=(/pres,0.5*(zgrid(k,c)+zgrid(k+1,c)),tmpc,tdpc,dir,spd/)
end do
end do
end subroutine

subroutine replay_locate(ns,nc,solve,me,nec,coc,latcell,loncell,lat,lon,cells,owned) bind(C)
use iso_c_binding
integer(c_int),value :: ns,nc,solve,me
integer(c_int) :: nec(nc),coc(me,nc),cells(ns),owned(ns)
real(c_float) :: latcell(nc),loncell(nc),lat(ns),lon(ns)
real(kind=RKIND),parameter :: pi_const=2.0_RKIND*asin(1.0_RKIND)
integer :: s,cell
cell=nc
do s=1,ns
cell=nearest_cell(lat(s)*pi_const/180.0_RKIND,lon(s)*pi_const/180.0_RKIND,cell,nc,me,nec,coc,latcell,loncell)
owned(s)=0;cells(s)=0
if(cell<=solve) then
owned(s)=1;cells(s)=cell
end if
end do
end subroutine

subroutine replay_saturation(n,p,t,liq,ice) bind(C)
use iso_c_binding
integer(c_int),value :: n
real(c_float) :: p(n),t(n),liq(n),ice(n)
integer :: i
do i=1,n
  liq(i)=rslf(p(i),t(i));ice(i)=rsif(p(i),t(i))
end do
end subroutine

subroutine replay_interp_prefix(nc,nz,lat,lev,pv,field,target,out) bind(C)
use iso_c_binding
integer(c_int),value :: nc,nz
integer(c_int) :: lev(nc)
real(c_float) :: lat(nc),pv(nz*nc+1),field(nz*nc+1),out(nc)
real(c_float),value :: target
real(kind=RKIND) :: missing,val
missing=-99999.0;val=target
! Sequence association preserves the pristine native column layout and prefix.
call interp_pv(nc,nz,val,lat,pv(2),field(2),out,missing,lev)
end subroutine

subroutine replay_interp(nc,nz,lat,lev,pv,field,target,out) bind(C)
use iso_c_binding
integer(c_int),value :: nc,nz
integer(c_int) :: lev(nc)
real(c_float) :: lat(nc),pv(nz,nc),field(nz,nc),out(nc)
real(c_float),value :: target
real(kind=RKIND) :: missing,val
missing=-99999.0;val=target
call interp_pv(nc,nz,val,lat,pv,field,out,missing,lev)
end subroutine

subroutine replay_mesh(nc,nz,me,nv,ne,nec,coc,eoc,coe,voc,cov,kite,area,dv,normal,tangent,vertical,z,ns,count,x,y,zr,w,vort,rho,scalar,out) bind(C)
use iso_c_binding
integer(c_int),value :: nc,nz,me,nv,ne,ns,count
integer(c_int) :: nec(nc+1),coc(me,nc+1),eoc(me,nc+1),coe(2,ne),voc(me,nc+1),cov(3,nv)
real(c_float) :: kite(3,nv),area(nc+1),dv(ne),normal(3,ne),tangent(3,2,nc+1),vertical(3,nc+1)
real(c_float) :: z(nz+1,nc+1),x(nz,nc+1),y(nz,nc+1),zr(nz,nc+1),w(nz+1,nc+1),vort(nz,nv+1)
real(c_float) :: rho(nz,nc+1),scalar(nz,nc+1),out(nz,nc+1)
real(kind=RKIND) :: curl(3),grad(3)
integer :: c,k
do c=1,ns
  do k=1,count
    call calc_gradxu_cell(curl,1,c,k,nz,nec(c),voc,kite,coc,eoc,coe,dv,normal,cov,tangent,vertical,z,area(c),x,y,zr,w,vort)
    curl=curl/rho(k,c)
    call calc_grad_cell(grad,c,k,nz,nec(c),voc,kite,coc,eoc,coe,dv,normal,cov,tangent,vertical,z,area(c),scalar)
    out(k,c)=dotProduct(curl,grad,3)*1.0e6
  end do
end do
end subroutine

subroutine replay_curl(ne,nv,nz,voe,dc,area,u,vort) bind(C)
use iso_c_binding
integer(c_int),value :: ne,nv,nz
integer(c_int) :: voe(2,ne)
real(c_float) :: dc(ne),area(nv),u(nz,ne),vort(nz,nv+1)
integer :: k
do k=1,nz
call calc_vertical_curl(vort(k,:),u(k,:),dc,area,voe,ne,nv)
end do
end subroutine

subroutine replay_prepare(n,tm,q,rz,zz,theta,rho,mix) bind(C)
use iso_c_binding
use mpas_constants,only:rvord
integer(c_int),value :: n
real(c_float) :: tm(n),q(n),rz(n),zz(n),theta(n),rho(n),mix(n)
integer :: i
do i=1,n
theta(i)=tm(i)/(1._RKIND+rvord*q(i))
rho(i)=rz(i)*zz(i)
mix(i)=rz(i)/(1._RKIND+rvord*q(i))
end do
end subroutine

subroutine replay_budget(nc,nz,ne,rho,euler,rhoedge,phys,w,lw,sw,bl,cu,mp,mix,diab) bind(C)
use iso_c_binding
integer(c_int),value :: nc,nz,ne
real(c_float) :: rho(nz,nc),euler(nz,ne),rhoedge(nz,ne),phys(nz,ne),w(nz+1,nc)
real(c_float) :: lw(nz,nc),sw(nz,nc),bl(nz,nc),cu(nz,nc),mp(nz,nc),mix(nz,nc),diab(nz,nc)
integer :: iCell,k,iEdge
diab=lw+sw+bl+cu+mp+mix
do iEdge=1,ne
do k=1,nz
phys(k,iEdge)=phys(k,iEdge)+euler(k,iEdge)/rhoedge(k,iEdge)
end do
end do
do iCell=1,nc
do k=2,nz
w(k,iCell)=w(k,iCell)/(.5*(rho(k-1,iCell)+rho(k,iCell)))
end do
end do
w(1,:)=w(1,:)/rho(1,:)
w(nz+1,:)=w(nz+1,:)/rho(nz,:)
end subroutine
'''
    budget=extract(pv,"calc_pvBudget","mpas_pv_diagnostics.F")
    budget_body=budget[budget.index("      allocate(varVerts"):budget.rindex("   end subroutine")]
    budget_body=budget_body.replace("call mpas_reconstruct(mesh, tend_u_phys,         &\n                               tenduX,tenduY,tenduZ,   &\n                               tenduZonal,tenduMerid)",
        "call replay_reconstruct(nCellsSolve,nVertLevels,maxEdges,nEdges,nEdgesOnCell,edgesOnCell,coeffs_reconstruct,tend_u_phys,tenduX,tenduY,tenduZ)")
    wrappers += r'''
subroutine replay_full_budget(nCells,nVertLevels,maxEdges,nVertices,nEdges,nCellsSolve,nEdgesOnCell,cellsOnCell,edgesOnCell,cellsOnEdge,verticesOnCell,cellsOnVertex,kiteAreasOnVertex,areaCell,dvEdge,edgeNormalVectors,cellTangentPlane,localVerticalUnitVectors,zgrid,verticesOnEdge,dcEdge,areaTriangle,coeffs_reconstruct,theta,rho,uReconstructX,uReconstructY,uReconstructZ,w,vorticity,present_terms,terms,tend_u_euler,rho_edge,tend_u_phys,tend_w_euler,outputs) bind(C)
use iso_c_binding
integer(c_int),value :: nCells,nVertLevels,maxEdges,nVertices,nEdges,nCellsSolve
integer(c_int) :: nEdgesOnCell(nCells+1),cellsOnCell(maxEdges,nCells+1),edgesOnCell(maxEdges,nCells+1),cellsOnEdge(2,nEdges),verticesOnCell(maxEdges,nCells+1),cellsOnVertex(3,nVertices),verticesOnEdge(2,nEdges),present_terms(6)
real(c_float) :: kiteAreasOnVertex(3,nVertices),areaCell(nCells+1),dvEdge(nEdges),edgeNormalVectors(3,nEdges),cellTangentPlane(3,2,nCells+1),localVerticalUnitVectors(3,nCells+1),zgrid(nVertLevels+1,nCells+1),dcEdge(nEdges),areaTriangle(nVertices),coeffs_reconstruct(3,maxEdges,nCells+1)
real(c_float) :: theta(nVertLevels,nCells+1),rho(nVertLevels,nCells+1),uReconstructX(nVertLevels,nCells+1),uReconstructY(nVertLevels,nCells+1),uReconstructZ(nVertLevels,nCells+1),w(nVertLevels+1,nCells+1),vorticity(nVertLevels,nVertices+1),tend_u_euler(nVertLevels,nEdges),rho_edge(nVertLevels,nEdges),tend_u_phys(nVertLevels,nEdges),tend_w_euler(nVertLevels+1,nCells+1)
real(c_float),target :: terms(nVertLevels,nCells+1,6),outputs(nVertLevels,nCells+1,8)
real(c_float),pointer :: rthratenlw(:,:),rthratensw(:,:),rthblten(:,:),rthcuten(:,:),dtheta_dt_mp(:,:),dtheta_dt_mix(:,:)
real(c_float),pointer :: depv_dt_lw(:,:),depv_dt_sw(:,:),depv_dt_bl(:,:),depv_dt_cu(:,:),depv_dt_mp(:,:),depv_dt_mix(:,:),depv_dt_diab(:,:),depv_dt_fric(:,:)
real(c_float),allocatable :: varVerts(:,:),tenduX(:,:),tenduY(:,:),tenduZ(:,:),tenduZonal(:,:),tenduMerid(:,:)
real(c_float) :: gradxu(3),gradtheta(3),gradxf(3),xyzLocal(3,3)
integer :: iCell,k,iEdge
nullify(rthratenlw,rthratensw,rthblten,rthcuten,dtheta_dt_mp,dtheta_dt_mix)
if(present_terms(1)/=0) rthratenlw=>terms(:,:,1)
if(present_terms(2)/=0) rthratensw=>terms(:,:,2)
if(present_terms(3)/=0) rthblten=>terms(:,:,3)
if(present_terms(4)/=0) rthcuten=>terms(:,:,4)
if(present_terms(5)/=0) dtheta_dt_mp=>terms(:,:,5)
if(present_terms(6)/=0) dtheta_dt_mix=>terms(:,:,6)
depv_dt_lw=>outputs(:,:,1);depv_dt_sw=>outputs(:,:,2);depv_dt_bl=>outputs(:,:,3);depv_dt_cu=>outputs(:,:,4)
depv_dt_mp=>outputs(:,:,5);depv_dt_mix=>outputs(:,:,6);depv_dt_diab=>outputs(:,:,7);depv_dt_fric=>outputs(:,:,8)
'''+budget_body+'\nend subroutine replay_full_budget\n'
    constants="""module mpas_kind_types
integer,parameter :: RKIND=kind(1.0)
end module
module mpas_constants
use mpas_kind_types
real(kind=RKIND),parameter :: omega=7.29212e-5_RKIND,rvord=461.6_RKIND/287.0_RKIND
end module
"""
    (destination/"reference.f90").write_text(constants+"\nmodule diagnostic_replay\nuse mpas_kind_types\ncontains\n"+"\n".join(bodies)+wrappers+"\nend module\n")
    (destination/"Makefile").write_text("FC=gfortran\nFFLAGS=-O3 -fPIC -shared -ffree-line-length-none -ffp-contract=off -fno-tree-vectorize -fno-unsafe-math-optimizations -Wall -Wextra -Wuninitialized\nall: reference.so reference-debug.so\nreference.so: reference.f90\n\t$(FC) $(FFLAGS) $< -o $@\nreference-coverage.so: reference.f90\n\t$(FC) $(FFLAGS) -fprofile-arcs -ftest-coverage $< -o $@\nreference-debug.so: reference.f90 reference.so\n\t$(FC) $(FFLAGS) -finit-real=snan $< -o $@\n")
    (destination/"source-windows.json").write_text(json.dumps(windows,indent=2)+"\n")
    for name,text in (("mpas_pv_diagnostics.F",pv),("mpas_soundings.F",snd),("mpas_cloud_diagnostics.F",cld),
                      ("mpas_vector_reconstruction.F",reconstruction)):
        (destination/name).write_text(text)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("source_root",type=Path)
    parser.add_argument("destination",type=Path)
    args=parser.parse_args()
    generate(args.source_root,args.destination)
