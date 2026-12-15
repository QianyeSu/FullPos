! Minimal CY50R1 infrastructure stubs and bind(C) Golden Reference wrappers
! for VSFLX, VLAMSK, SURFSEB_CTL, VSURF (LEAGS=.FALSE.), VEVAP, CANALB, and SPPGUST.
! Scientific routines are compiled directly and unmodified from official OpenIFS CY50R1
! source files (Adehill/openifs@19586bc5de41a2713a6f112bae071336b8792e0d).

MODULE YOMHOOK
  USE PARKIND1, ONLY : JPIM, JPRB
  IMPLICIT NONE
  INTEGER, PARAMETER :: JPHOOK = KIND(1.0D0)
  LOGICAL :: LHOOK = .FALSE.
CONTAINS
  SUBROUTINE DR_HOOK(CDNAME, KSWITCH, PKEY)
    CHARACTER(LEN=*), INTENT(IN) :: CDNAME
    INTEGER(KIND=JPIM), INTENT(IN) :: KSWITCH
    REAL(KIND=JPHOOK), INTENT(INOUT) :: PKEY
    IF (.FALSE.) PKEY = REAL(KSWITCH + LEN_TRIM(CDNAME), KIND=JPHOOK)
  END SUBROUTINE DR_HOOK
END MODULE YOMHOOK

MODULE YOMLUN1S
  USE PARKIND1, ONLY : JPIM
  IMPLICIT NONE
  INTEGER(KIND=JPIM) :: NULOUT = 68
  INTEGER(KIND=JPIM) :: NULNAM = 69
  INTEGER(KIND=JPIM) :: NULERR = 0
END MODULE YOMLUN1S

MODULE ABORT_SURF_MOD
  IMPLICIT NONE
CONTAINS
  SUBROUTINE ABORT_SURF(CDTEXT)
    CHARACTER(LEN=*), INTENT(IN) :: CDTEXT
    WRITE(0, '(A)') 'OPENIFS_CY50R1_ABORT_SURF: ' // TRIM(CDTEXT)
    STOP 1
  END SUBROUTINE ABORT_SURF
END MODULE ABORT_SURF_MOD

! === SPLIT_CY50R1_LS_MID_STUBS ===

MODULE COTWORESTRESS_MOD
  USE PARKIND1, ONLY : JPIM, JPRB
  USE YOS_CST, ONLY : TCST
  USE YOS_AGS, ONLY : TAGS
  USE YOS_AGF, ONLY : TAGF
  USE YOS_VEG, ONLY : TVEG
  USE YOS_FLAKE, ONLY : TFLAKE
  IMPLICIT NONE
CONTAINS
  SUBROUTINE COTWORESTRESS(KIDIA, KFDIA, KLON, KVTYPE, KTILE, KCO2TYP, PFRTI, &
   & PTM1, PQM1, PCM1, PAPHM1, PTSKM1M, PTSOIL, PEVAP, PLAI, &
   & PSRFD, PRAQ, PMU0, PF2, PQS, PSSDP2, &
   & YDCST, YDAGS, YDAGF, YDVEG, YDFLAKE, &
   & PAN, PAG, PRD, PWET, PDSP, PDMAXT)
    INTEGER(KIND=JPIM), INTENT(IN) :: KIDIA, KFDIA, KLON, KTILE
    INTEGER(KIND=JPIM), INTENT(IN) :: KVTYPE(:), KCO2TYP(:)
    REAL(KIND=JPRB), INTENT(IN) :: PFRTI(:,:), PTM1(:), PQM1(:), PCM1(:), PAPHM1(:)
    REAL(KIND=JPRB), INTENT(IN) :: PTSKM1M(:), PTSOIL(:), PEVAP(:), PLAI(:)
    REAL(KIND=JPRB), INTENT(IN) :: PSRFD(:), PRAQ(:), PMU0(:), PF2(:), PQS(:), PSSDP2(:,:)
    TYPE(TCST), INTENT(IN) :: YDCST
    TYPE(TAGS), INTENT(IN) :: YDAGS
    TYPE(TAGF), INTENT(IN) :: YDAGF
    TYPE(TVEG), INTENT(IN) :: YDVEG
    TYPE(TFLAKE), INTENT(IN) :: YDFLAKE
    REAL(KIND=JPRB), INTENT(OUT) :: PAN(:), PAG(:), PRD(:), PWET(:), PDSP(:), PDMAXT(:)
    PAN(KIDIA:KFDIA) = 0.0_JPRB
    PAG(KIDIA:KFDIA) = 0.0_JPRB
    PRD(KIDIA:KFDIA) = 0.0_JPRB
    PWET(KIDIA:KFDIA) = 0.0_JPRB
    PDSP(KIDIA:KFDIA) = 0.0_JPRB
    PDMAXT(KIDIA:KFDIA) = 0.0_JPRB
  END SUBROUTINE COTWORESTRESS
END MODULE COTWORESTRESS_MOD

MODULE BVOC_EMIS_MOD
  USE PARKIND1, ONLY : JPIM, JPRB
  USE YOS_BVOC, ONLY : TBVOC
  USE YOS_AGF, ONLY : TAGF
  IMPLICIT NONE
CONTAINS
  SUBROUTINE BVOC_EMIS(KIDIA, KFDIA, KLON, KTILE, KVTYPE, &
   & PPPFD_TOA, PTM1, PCM1, PTSKM1M, PTSOIL, &
   & PLAI, PLAIP, PSRFD, PMU0, PLAT, PAVGPAR, PISOP_EP, &
   & YDBVOC, YDAGF, PBVOCDIAG, PBVOCFLUX)
    INTEGER(KIND=JPIM), INTENT(IN) :: KIDIA, KFDIA, KLON, KTILE, KVTYPE(:)
    REAL(KIND=JPRB), INTENT(IN) :: PPPFD_TOA, PTM1(:), PCM1(:), PTSKM1M(:), PTSOIL(:)
    REAL(KIND=JPRB), INTENT(IN) :: PLAI(:), PLAIP(:), PSRFD(:), PMU0(:), PLAT(:)
    REAL(KIND=JPRB), INTENT(IN) :: PAVGPAR(:), PISOP_EP(:)
    TYPE(TBVOC), INTENT(IN) :: YDBVOC
    TYPE(TAGF), INTENT(IN) :: YDAGF
    REAL(KIND=JPRB), INTENT(OUT) :: PBVOCDIAG(:,:), PBVOCFLUX(:,:)
    PBVOCDIAG(KIDIA:KFDIA,:) = 0.0_JPRB
    PBVOCFLUX(KIDIA:KFDIA,:) = 0.0_JPRB
  END SUBROUTINE BVOC_EMIS
END MODULE BVOC_EMIS_MOD

MODULE COTWO_MOD
  USE PARKIND1, ONLY : JPIM, JPRB
  USE YOS_AGS, ONLY : TAGS
  IMPLICIT NONE
CONTAINS
  SUBROUTINE COTWO(KIDIA, KFDIA, KLON, LDLAND, PAN, PAG, PRD, PGS, &
   & PGS_D, PRCO2, PDSPOPT, PDMAX, PIAOPT, PGAMM, YDAGS, &
   & PFZERO, PGMES, PEPSO, PAMMAX)
    INTEGER(KIND=JPIM), INTENT(IN) :: KIDIA, KFDIA, KLON
    LOGICAL, INTENT(IN) :: LDLAND(:)
    REAL(KIND=JPRB), INTENT(INOUT) :: PAN(:)
    REAL(KIND=JPRB), INTENT(OUT) :: PAG(:), PRD(:), PGS(:)
    REAL(KIND=JPRB), INTENT(IN) :: PGS_D(:), PRCO2(:), PDSPOPT(:), PDMAX(:), PIAOPT(:)
    REAL(KIND=JPRB), INTENT(IN) :: PGAMM(:), PFZERO(:), PGMES(:), PEPSO(:), PAMMAX(:)
    TYPE(TAGS), INTENT(IN) :: YDAGS
    PAG(KIDIA:KFDIA) = 0.0_JPRB
    PRD(KIDIA:KFDIA) = 0.0_JPRB
    PGS(KIDIA:KFDIA) = 0.0_JPRB
  END SUBROUTINE COTWO
END MODULE COTWO_MOD

! === SPLIT_CY50R1_LS_WRAPPERS ===

MODULE CY50R1_LS_BRIDGE
  USE, INTRINSIC :: ISO_C_BINDING, ONLY : C_DOUBLE, C_INT
  USE PARKIND1, ONLY : JPIM, JPRB
  USE YOMLUN1S, ONLY : NULOUT, NULNAM
  USE YOS_DIM, ONLY : TDIM
  USE YOS_CST, ONLY : TCST
  USE YOS_EXC, ONLY : TEXC
  USE YOS_VEG, ONLY : TVEG
  USE YOS_FLAKE, ONLY : TFLAKE
  USE YOS_SOIL, ONLY : TSOIL
  USE YOS_URB, ONLY : TURB
  USE YOS_AGS, ONLY : TAGS
  USE YOS_AGF, ONLY : TAGF
  USE YOS_BVOC, ONLY : TBVOC
  USE YOS_NAMPARS1, ONLY : TESURF
  USE YOMSURF_SSDP_MOD, ONLY : NSSDP2D, NSSDP3D
  USE RDNML_PARAMS, ONLY : RDNML_SNOW, RDNML_SOIL, RDNML_VEG, RDNML_AGS, &
   & RDNML_FLAKE, RDNML_EXC, RDNML_URB
  USE SUSSURF_PARAMS_MOD, ONLY : SUSSURF_PARAMS
  USE SUSCST_MOD, ONLY : SUSCST
  USE SUSTHF_MOD, ONLY : SUSTHF
  USE SUSSOIL_MOD, ONLY : SUSSOIL
  USE SUSVEG_MOD, ONLY : SUSVEG
  USE SUVEXC_MOD, ONLY : SUVEXC
  USE SUVEXCS_MOD, ONLY : SUVEXCS
  USE SUSFLAKE_MOD, ONLY : SUSFLAKE
  USE SUSURB_MOD, ONLY : SUSURB
  USE SUSDP_DFLT_CTL_MOD, ONLY : SUSDP_DFLT_CTL
  USE SUSDP_DERIV_CTL_MOD, ONLY : SUSDP_DERIV_CTL
  USE VSFLX_MOD, ONLY : VSFLX
  USE VLAMSK_MOD, ONLY : VLAMSK
  USE SURFSEB_CTL_MOD, ONLY : SURFSEB_CTL
  USE VSURF_MOD, ONLY : VSURF
  USE VEVAP_MOD, ONLY : VEVAP
  USE CANALB_MOD, ONLY : CANALB
  USE SPPGUST_MOD, ONLY : SPPGUST
  IMPLICIT NONE

CONTAINS

  SUBROUTINE SETUP_SURF_STATE(KLEVS, KTILES, LELWDD, LELWTL, LESKTI5, LESKTI8, &
   & LEOCSA, LEVGEN, LEURBAN, YDDIM, YDCST, YDEXC, YDVEG, YDFLAKE, YDSOIL, YDURB, YDAGS)
    INTEGER(KIND=JPIM), INTENT(IN) :: KLEVS, KTILES
    LOGICAL, INTENT(IN) :: LELWDD, LELWTL, LESKTI5, LESKTI8, LEOCSA, LEVGEN, LEURBAN
    TYPE(TDIM), INTENT(OUT) :: YDDIM
    TYPE(TCST), INTENT(OUT) :: YDCST
    TYPE(TEXC), INTENT(OUT) :: YDEXC
    TYPE(TVEG), INTENT(OUT) :: YDVEG
    TYPE(TFLAKE), INTENT(OUT) :: YDFLAKE
    TYPE(TSOIL), INTENT(OUT) :: YDSOIL
    TYPE(TURB), INTENT(OUT) :: YDURB
    TYPE(TAGS), INTENT(OUT) :: YDAGS
    TYPE(TESURF) :: ZTMP_SURF

    OPEN(UNIT=NULOUT, STATUS='SCRATCH')
    OPEN(UNIT=NULNAM, STATUS='SCRATCH')
    WRITE(NULNAM, '(A)') '&NAMPARSNOW /'
    WRITE(NULNAM, '(A)') '&NAMPARSOIL /'
    WRITE(NULNAM, '(A)') '&NAMPARVEG /'
    WRITE(NULNAM, '(A)') '&NAMPARAGS /'
    WRITE(NULNAM, '(A)') '&NAMPARFLAKE /'
    WRITE(NULNAM, '(A)') '&NAMPAREXC /'
    WRITE(NULNAM, '(A)') '&NAMPARURB /'
    REWIND(NULNAM)

    CALL RDNML_SNOW(ZTMP_SURF)
    CALL RDNML_SOIL(ZTMP_SURF)
    CALL RDNML_VEG(ZTMP_SURF)
    CALL RDNML_AGS(ZTMP_SURF)
    CALL RDNML_FLAKE(ZTMP_SURF)
    CALL RDNML_EXC(ZTMP_SURF)
    CALL RDNML_URB(ZTMP_SURF)
    CLOSE(NULNAM)
    CLOSE(NULOUT)

    YDDIM%NCSS = KLEVS
    YDDIM%NTILES = KTILES
    YDDIM%NCSNEC = 1_JPIM
    YDDIM%NMONTH = 12_JPIM

    CALL SUSSURF_PARAMS(ZTMP_SURF, YDSOIL, YDVEG, YDAGS, YDFLAKE, YDEXC, YDURB)
    CALL SUSCST(1.0_JPRB, 1.0_JPRB, YDCST)
    CALL SUSTHF(YDCST)
    CALL SUSSOIL(0.0_JPRB, LEVGEN, .FALSE., .TRUE., .FALSE., .TRUE., 1_JPIM, &
     & YDDIM, YDCST, YDSOIL, 0.5_JPRB, PRCIMIN=0.0_JPRB)
    CALL SUSVEG(.FALSE., .FALSE., .FALSE., .FALSE., .FALSE., 0.0_JPRB, &
     & 0_JPIM, YDDIM, YDCST, YDSOIL, YDVEG)
    CALL SUVEXC(.TRUE., .TRUE., LEOCSA, .FALSE., .FALSE., .FALSE., .FALSE., &
     & .FALSE., .FALSE., 0.0_JPRB, 0.0_JPRB, 1.0_JPRB, YDEXC)
    CALL SUVEXCS
    CALL SUSFLAKE(.TRUE., 1_JPIM, YDFLAKE)
    CALL SUSURB(LEURBAN, YDURB)

    YDSOIL%LESKTI5 = LESKTI5
    YDSOIL%LESKTI8 = LESKTI8
    YDSOIL%LEVGEN = LEVGEN
    YDEXC%LELWDD = LELWDD
    YDEXC%LELWTL = LELWTL
    YDEXC%LEOCSA = LEOCSA
    YDURB%LEURBAN = LEURBAN
    YDVEG%LEAGS = .FALSE.
    YDVEG%LECTESSEL = .FALSE.
  END SUBROUTINE SETUP_SURF_STATE

  SUBROUTINE BUILD_SSDP_DEFAULTS(KLON, KLEVS, KTVL, KTVH, KSOTY, YDCST, YDVEG, YDSOIL, YDAGS, PSSDP2, PSSDP3)
    INTEGER(KIND=JPIM), INTENT(IN) :: KLON, KLEVS
    INTEGER(KIND=JPIM), INTENT(IN) :: KTVL(KLON), KTVH(KLON), KSOTY(KLON)
    TYPE(TCST), INTENT(IN) :: YDCST
    TYPE(TVEG), INTENT(IN) :: YDVEG
    TYPE(TSOIL), INTENT(IN) :: YDSOIL
    TYPE(TAGS), INTENT(INOUT) :: YDAGS
    REAL(KIND=JPRB), INTENT(OUT) :: PSSDP2(KLON, NSSDP2D)
    REAL(KIND=JPRB), INTENT(OUT) :: PSSDP3(KLON, KLEVS, NSSDP3D)
    REAL(KIND=JPRB) :: ZPTVL(KLON), ZPTVH(KLON), ZPSLT(KLON)
    INTEGER(KIND=JPIM) :: JL

    IF (.NOT. ALLOCATED(YDAGS%RVAH)) THEN
      ALLOCATE(YDAGS%RVAH(0:20), YDAGS%RVAMMAX(0:20), YDAGS%RVBH(0:20), YDAGS%RVCE(0:20), &
       & YDAGS%RVCF(0:20), YDAGS%RVCNA(0:20), YDAGS%RVDMAX(0:20), YDAGS%RVEPSO(0:20), &
       & YDAGS%RVF2I(0:20), YDAGS%RVFZEROST(0:20), YDAGS%RVGAMM(0:20), YDAGS%RVGC(0:20), &
       & YDAGS%RVGMES(0:20), YDAGS%RVLAIMIN(0:20), YDAGS%RVQDAMMAX(0:20), YDAGS%RVQDGAMM(0:20), &
       & YDAGS%RVQDGMES(0:20), YDAGS%RVSEFOLD(0:20), YDAGS%RVT1AMMAX(0:20), YDAGS%RVT1GMES(0:20), &
       & YDAGS%RVT2AMMAX(0:20), YDAGS%RVT2GMES(0:20), YDAGS%RVTOPT(0:20), YDAGS%RXBOMEGAM(0:20))
    ENDIF
    YDAGS%RVAH = 0.0_JPRB; YDAGS%RVAMMAX = 0.0_JPRB; YDAGS%RVBH = 0.0_JPRB
    YDAGS%RVCE = 0.0_JPRB; YDAGS%RVCF = 0.0_JPRB; YDAGS%RVCNA = 0.0_JPRB
    YDAGS%RVDMAX = 0.0_JPRB; YDAGS%RVEPSO = 0.0_JPRB; YDAGS%RVF2I = 0.0_JPRB
    YDAGS%RVFZEROST = 0.0_JPRB; YDAGS%RVGAMM = 0.0_JPRB; YDAGS%RVGC = 0.0_JPRB
    YDAGS%RVGMES = 0.0_JPRB; YDAGS%RVLAIMIN = 0.0_JPRB; YDAGS%RVQDAMMAX = 0.0_JPRB
    YDAGS%RVQDGAMM = 0.0_JPRB; YDAGS%RVQDGMES = 0.0_JPRB; YDAGS%RVSEFOLD = 0.0_JPRB
    YDAGS%RVT1AMMAX = 0.0_JPRB; YDAGS%RVT1GMES = 0.0_JPRB; YDAGS%RVT2AMMAX = 0.0_JPRB
    YDAGS%RVT2GMES = 0.0_JPRB; YDAGS%RVTOPT = 0.0_JPRB; YDAGS%RXBOMEGAM = 0.0_JPRB

    PSSDP2 = 0.0_JPRB
    PSSDP3 = 0.0_JPRB
    DO JL = 1, KLON
      ZPTVL(JL) = REAL(KTVL(JL), KIND=JPRB)
      ZPTVH(JL) = REAL(KTVH(JL), KIND=JPRB)
      ZPSLT(JL) = REAL(KSOTY(JL), KIND=JPRB)
    ENDDO
    CALL SUSDP_DFLT_CTL(ZPTVL, ZPTVH, ZPSLT, KLEVS, PSSDP2, PSSDP3, YDVEG, YDSOIL, YDAGS)
    CALL SUSDP_DERIV_CTL(1_JPIM, KLON, ZPSLT, KLEVS, PSSDP2, PSSDP3, YDVEG, YDSOIL, YDAGS, YDCST)
  END SUBROUTINE BUILD_SSDP_DEFAULTS

  SUBROUTINE cy50r1_ls_vsflx(klon, ptmst, prvdifts, u, v, t, q, ps, cptgz_lev, cpts, qs, &
   & cfm, cfh, cfq, cair, csat, u_curr, v_curr, kmfl, khfl, kqfl) BIND(C, NAME="cy50r1_ls_vsflx")
    INTEGER(C_INT), VALUE :: klon
    REAL(C_DOUBLE), VALUE :: ptmst, prvdifts
    REAL(C_DOUBLE), INTENT(IN) :: u(klon), v(klon), t(klon), q(klon), ps(klon)
    REAL(C_DOUBLE), INTENT(IN) :: cptgz_lev(klon), cpts(klon), qs(klon)
    REAL(C_DOUBLE), INTENT(IN) :: cfm(klon), cfh(klon), cfq(klon), cair(klon), csat(klon)
    REAL(C_DOUBLE), INTENT(IN) :: u_curr(klon), v_curr(klon)
    REAL(C_DOUBLE), INTENT(OUT) :: kmfl(klon), khfl(klon), kqfl(klon)
    TYPE(TDIM) :: YDDIM
    TYPE(TCST) :: YDCST
    TYPE(TEXC) :: YDEXC
    TYPE(TVEG) :: YDVEG
    TYPE(TFLAKE) :: YDFLAKE
    TYPE(TSOIL) :: YDSOIL
    TYPE(TURB) :: YDURB
    TYPE(TAGS) :: YDAGS

    CALL SETUP_SURF_STATE(4_JPIM, 10_JPIM, .FALSE., .FALSE., .TRUE., .TRUE., .FALSE., .TRUE., .TRUE., &
     & YDDIM, YDCST, YDEXC, YDVEG, YDFLAKE, YDSOIL, YDURB, YDAGS)
    CALL VSFLX(1_JPIM, klon, klon, REAL(ptmst, JPRB), REAL(prvdifts, JPRB), &
     & u, v, t, q, ps, cptgz_lev, cpts, qs, cfm, cfh, cfq, cair, csat, u_curr, v_curr, &
     & YDCST, kmfl, khfl, kqfl)
  END SUBROUTINE cy50r1_ls_vsflx

  SUBROUTINE cy50r1_ls_vlamsk(klon, ktiles, ptstep, lsicoup_i, leskti5_i, leskti8_i, &
   & ldsice_i, ktvl, ktvh, ksoty, tskm1m, tsrf, snm_top, rsn_top, wsa_top, lamsk) &
   & BIND(C, NAME="cy50r1_ls_vlamsk")
    INTEGER(C_INT), VALUE :: klon, ktiles, lsicoup_i, leskti5_i, leskti8_i
    REAL(C_DOUBLE), VALUE :: ptstep
    INTEGER(C_INT), INTENT(IN) :: ldsice_i(klon), ktvl(klon), ktvh(klon), ksoty(klon)
    REAL(C_DOUBLE), INTENT(IN) :: tskm1m(klon, ktiles), tsrf(klon, ktiles)
    REAL(C_DOUBLE), INTENT(IN) :: snm_top(klon), rsn_top(klon), wsa_top(klon)
    REAL(C_DOUBLE), INTENT(OUT) :: lamsk(klon, ktiles)
    TYPE(TDIM) :: YDDIM
    TYPE(TCST) :: YDCST
    TYPE(TEXC) :: YDEXC
    TYPE(TVEG) :: YDVEG
    TYPE(TFLAKE) :: YDFLAKE
    TYPE(TSOIL) :: YDSOIL
    TYPE(TURB) :: YDURB
    TYPE(TAGS) :: YDAGS
    LOGICAL :: ZLDSICE(klon)
    REAL(KIND=JPRB) :: ZSNM(klon, 1), ZPRSN(klon, 1), ZPSNTICE(klon), ZPWSA(klon, 4)
    REAL(KIND=JPRB) :: ZSSDP2(klon, NSSDP2D), ZSSDP3(klon, 4, NSSDP3D)
    INTEGER(KIND=JPIM) :: JL

    CALL SETUP_SURF_STATE(4_JPIM, ktiles, .FALSE., .FALSE., (leskti5_i /= 0), (leskti8_i /= 0), &
     & .FALSE., .TRUE., .TRUE., YDDIM, YDCST, YDEXC, YDVEG, YDFLAKE, YDSOIL, YDURB, YDAGS)
    CALL BUILD_SSDP_DEFAULTS(klon, 4_JPIM, ktvl, ktvh, ksoty, YDCST, YDVEG, YDSOIL, YDAGS, ZSSDP2, ZSSDP3)
    ZPSNTICE = 0.0_JPRB
    ZPWSA = 0.0_JPRB
    DO JL = 1, klon
      ZLDSICE(JL) = (ldsice_i(JL) /= 0)
      ZSNM(JL, 1) = snm_top(JL)
      ZPRSN(JL, 1) = rsn_top(JL)
      ZPWSA(JL, 1) = wsa_top(JL)
    ENDDO
    CALL VLAMSK(1_JPIM, klon, klon, ktiles, ZLDSICE, ktvl, ktvh, &
     & REAL(ptstep, JPRB), tskm1m, tsrf, ZSNM, ZPRSN, ZPSNTICE, ZPWSA, ZSSDP2, ZSSDP3, &
     & YDCST, YDVEG, YDSOIL, YDURB, (lsicoup_i /= 0), lamsk)
  END SUBROUTINE cy50r1_ls_vlamsk

  SUBROUTINE cy50r1_ls_surfseb(klon, ktiles, lelwdd_i, lelwtl_i, ktvl, ktvh, &
   & sskm1m, tskm1m, qskm1m, dqsdt, rhochu, rhocqu, alphal, alphas, ssrfl, frti, tsrf, lamsk, &
   & slrfl, tskrad, emis, asl, bsl, aql, bql, hlice, &
   & js, jq, ssk, tsk, ssh, slh, str, g0, sl, ql) BIND(C, NAME="cy50r1_ls_surfseb")
    INTEGER(C_INT), VALUE :: klon, ktiles, lelwdd_i, lelwtl_i
    INTEGER(C_INT), INTENT(IN) :: ktvl(klon), ktvh(klon)
    REAL(C_DOUBLE), INTENT(IN) :: sskm1m(klon, ktiles), tskm1m(klon, ktiles), qskm1m(klon, ktiles)
    REAL(C_DOUBLE), INTENT(IN) :: dqsdt(klon, ktiles), rhochu(klon, ktiles), rhocqu(klon, ktiles)
    REAL(C_DOUBLE), INTENT(IN) :: alphal(klon, ktiles), alphas(klon, ktiles), ssrfl(klon, ktiles)
    REAL(C_DOUBLE), INTENT(IN) :: frti(klon, ktiles), tsrf(klon, ktiles), lamsk(klon, ktiles)
    REAL(C_DOUBLE), INTENT(IN) :: slrfl(klon), tskrad(klon), emis(klon)
    REAL(C_DOUBLE), INTENT(IN) :: asl(klon), bsl(klon), aql(klon), bql(klon), hlice(klon)
    REAL(C_DOUBLE), INTENT(OUT) :: js(klon, ktiles), jq(klon, ktiles), ssk(klon, ktiles)
    REAL(C_DOUBLE), INTENT(OUT) :: tsk(klon, ktiles), ssh(klon, ktiles), slh(klon, ktiles)
    REAL(C_DOUBLE), INTENT(OUT) :: str(klon, ktiles), g0(klon, ktiles)
    REAL(C_DOUBLE), INTENT(OUT) :: sl(klon), ql(klon)
    TYPE(TDIM) :: YDDIM
    TYPE(TCST) :: YDCST
    TYPE(TEXC) :: YDEXC
    TYPE(TVEG) :: YDVEG
    TYPE(TFLAKE) :: YDFLAKE
    TYPE(TSOIL) :: YDSOIL
    TYPE(TURB) :: YDURB
    TYPE(TAGS) :: YDAGS
    INTEGER(KIND=JPIM) :: ZKSOTY(klon)
    REAL(KIND=JPRB) :: ZSNM(klon), ZPRSN(klon), ZTHKICE(klon), ZPSNTICE(klon)
    REAL(KIND=JPRB) :: ZSSDP2(klon, NSSDP2D), ZSSDP3(klon, 4, NSSDP3D)

    CALL SETUP_SURF_STATE(4_JPIM, ktiles, (lelwdd_i /= 0), (lelwtl_i /= 0), .TRUE., .TRUE., &
     & .FALSE., .TRUE., .TRUE., YDDIM, YDCST, YDEXC, YDVEG, YDFLAKE, YDSOIL, YDURB, YDAGS)
    ZKSOTY = 2_JPIM
    CALL BUILD_SSDP_DEFAULTS(klon, 4_JPIM, ktvl, ktvh, ZKSOTY, YDCST, YDVEG, YDSOIL, YDAGS, ZSSDP2, ZSSDP3)
    ZSNM = 0.0_JPRB
    ZPRSN = 100.0_JPRB
    ZTHKICE = 0.0_JPRB
    ZPSNTICE = 0.0_JPRB
    CALL SURFSEB_CTL(1_JPIM, klon, klon, ktiles, ktvl, ktvh, &
     & 900.0_JPRB, sskm1m, tskm1m, qskm1m, dqsdt, rhochu, rhocqu, &
     & alphal, alphas, ssrfl, frti, tsrf, lamsk, &
     & ZSNM, ZPRSN, hlice, &
     & slrfl, tskrad, emis, asl, bsl, aql, bql, &
     & ZTHKICE, ZPSNTICE, ZSSDP2, &
     & YDCST, YDEXC, YDVEG, YDFLAKE, YDSOIL, YDURB, &
     & js, jq, ssk, tsk, ssh, slh, str, g0, sl, ql, .FALSE.)
  END SUBROUTINE cy50r1_ls_surfseb

  SUBROUTINE cy50r1_ls_vsurf(klon, klevs, ktile, leocsa_i, levgen_i, leurban_i, &
   & ktvl, ktvh, ksoty, wsa_m1m, tsa_m1m, t_lev, q_lev, p_surf, tsk_m1m, srfd, raq, &
   & plail, plaih, frti_7, frti_8, frti_9, &
   & qs, dqs_dt, qsam, cpts, wetb, wetl, wetlu, weth, weths) BIND(C, NAME="cy50r1_ls_vsurf")
    INTEGER(C_INT), VALUE :: klon, klevs, ktile, leocsa_i, levgen_i, leurban_i
    INTEGER(C_INT), INTENT(IN) :: ktvl(klon), ktvh(klon), ksoty(klon)
    REAL(C_DOUBLE), INTENT(IN) :: wsa_m1m(klon, klevs), tsa_m1m(klon, klevs)
    REAL(C_DOUBLE), INTENT(IN) :: t_lev(klon), q_lev(klon), p_surf(klon), tsk_m1m(klon)
    REAL(C_DOUBLE), INTENT(IN) :: srfd(klon), raq(klon), plail(klon), plaih(klon)
    REAL(C_DOUBLE), INTENT(IN) :: frti_7(klon), frti_8(klon), frti_9(klon)
    REAL(C_DOUBLE), INTENT(OUT) :: qs(klon), dqs_dt(klon), qsam(klon), cpts(klon)
    REAL(C_DOUBLE), INTENT(INOUT) :: wetb(klon), wetl(klon), wetlu(klon), weth(klon), weths(klon)
    TYPE(TDIM) :: YDDIM
    TYPE(TCST) :: YDCST
    TYPE(TEXC) :: YDEXC
    TYPE(TVEG) :: YDVEG
    TYPE(TFLAKE) :: YDFLAKE
    TYPE(TSOIL) :: YDSOIL
    TYPE(TURB) :: YDURB
    TYPE(TAGS) :: YDAGS
    TYPE(TAGF) :: YDAGF
    TYPE(TBVOC) :: YDBVOC
    INTEGER(KIND=JPIM) :: ZKCO2(klon), ZKVEG(klon, 10), ZKVEG_WET(klon)
    REAL(KIND=JPRB) :: ZLAI(klon), ZMU0(klon), ZLAT(klon), ZPCO2(klon), ZFRTI(klon, 10)
    REAL(KIND=JPRB) :: ZPAVGPAR(klon), ZPISOP(klon), ZPCM(klon), ZPEVAP(klon)
    REAL(KIND=JPRB) :: ZPAN(klon), ZPAG(klon), ZPRD(klon), ZPWLIQ(klon, klevs)
    REAL(KIND=JPRB) :: ZBVOCF(klon, 1), ZBVOCD(klon, 2), ZDHVEGS(klon, 10, 10), ZEXDIAG(klon, 16)
    REAL(KIND=JPRB) :: ZSSDP2(klon, NSSDP2D), ZSSDP3(klon, klevs, NSSDP3D)
    INTEGER(KIND=JPIM) :: JL

    CALL SETUP_SURF_STATE(klevs, 10_JPIM, .FALSE., .FALSE., .TRUE., .TRUE., &
     & (leocsa_i /= 0), (levgen_i /= 0), (leurban_i /= 0), &
     & YDDIM, YDCST, YDEXC, YDVEG, YDFLAKE, YDSOIL, YDURB, YDAGS)
    CALL BUILD_SSDP_DEFAULTS(klon, klevs, ktvl, ktvh, ksoty, YDCST, YDVEG, YDSOIL, YDAGS, ZSSDP2, ZSSDP3)
    YDBVOC%LEMIS_BVOC = .FALSE.
    ZKCO2 = 1_JPIM
    ZKVEG = 1_JPIM
    ZKVEG_WET = 1_JPIM
    ZLAI = 1.0_JPRB
    ZMU0 = 0.5_JPRB
    ZLAT = 0.0_JPRB
    ZPCO2 = 0.0_JPRB
    ZPAVGPAR = 0.0_JPRB
    ZPISOP = 0.0_JPRB
    ZPCM = 0.0_JPRB
    ZPEVAP = 0.0_JPRB
    ZEXDIAG = 0.0_JPRB
    ZFRTI = 0.0_JPRB
    DO JL = 1, klon
      ZFRTI(JL, 7) = frti_7(JL)
      ZFRTI(JL, 8) = frti_8(JL)
      ZFRTI(JL, 9) = frti_9(JL)
    ENDDO
    qsam = 0.0_JPRB
    CALL VSURF(1_JPIM, klon, klon, 10_JPIM, klevs, ktile, &
     & ktvl, ZKCO2, ktvh, 1_JPIM, ZKVEG, ZKVEG_WET, 0.0_JPRB, &
     & ZLAI, ZLAI, ZLAI, ZMU0, ZLAT, ZPCO2, &
     & ZFRTI, plail, plaih, ZPAVGPAR, ZPISOP, &
     & t_lev, q_lev, ZPCM, p_surf, &
     & tsk_m1m, wsa_m1m, tsa_m1m, ksoty, &
     & srfd, raq, qsam, qs, dqs_dt, &
     & wetb, cpts, wetl, wetlu, weth, weths, &
     & ZPEVAP, ZPAN, ZPAG, ZPRD, ZPWLIQ, ZBVOCF, ZBVOCD, ZDHVEGS, ZEXDIAG, &
     & ZSSDP2, ZSSDP3, YDCST, YDVEG, YDBVOC, YDEXC, YDAGS, YDAGF, YDSOIL, YDFLAKE, YDURB)
  END SUBROUTINE cy50r1_ls_vsurf

  SUBROUTINE cy50r1_ls_vevap(klon, ktile, ptmst, wlmx, t_lev, q_lev, p_surf, tsk_m1m, tsa_m1m, &
   & qs, cfq, wetb, wetl, wetlu, weth, weths, cpts, csat, cair, cptsu, csatu, cairu, csnw) &
   & BIND(C, NAME="cy50r1_ls_vevap")
    INTEGER(C_INT), VALUE :: klon, ktile
    REAL(C_DOUBLE), VALUE :: ptmst
    REAL(C_DOUBLE), INTENT(IN) :: wlmx(klon), t_lev(klon), q_lev(klon), p_surf(klon)
    REAL(C_DOUBLE), INTENT(IN) :: tsk_m1m(klon), tsa_m1m(klon), qs(klon), cfq(klon)
    REAL(C_DOUBLE), INTENT(IN) :: wetb(klon), wetl(klon), wetlu(klon), weth(klon), weths(klon)
    REAL(C_DOUBLE), INTENT(OUT) :: cpts(klon), csat(klon), cair(klon)
    REAL(C_DOUBLE), INTENT(OUT) :: cptsu(klon), csatu(klon), cairu(klon), csnw(klon)
    TYPE(TDIM) :: YDDIM
    TYPE(TCST) :: YDCST
    TYPE(TEXC) :: YDEXC
    TYPE(TVEG) :: YDVEG
    TYPE(TFLAKE) :: YDFLAKE
    TYPE(TSOIL) :: YDSOIL
    TYPE(TURB) :: YDURB
    TYPE(TAGS) :: YDAGS
    REAL(KIND=JPRB) :: ZDHVEGS(klon, 10, 10)

    CALL SETUP_SURF_STATE(4_JPIM, 10_JPIM, .FALSE., .FALSE., .TRUE., .TRUE., .FALSE., .TRUE., .TRUE., &
     & YDDIM, YDCST, YDEXC, YDVEG, YDFLAKE, YDSOIL, YDURB, YDAGS)
    ZDHVEGS = 0.0_JPRB
    csnw = 0.0_JPRB
    CALL VEVAP(1_JPIM, klon, klon, REAL(ptmst, JPRB), ktile, wlmx, t_lev, q_lev, p_surf, &
     & tsk_m1m, tsa_m1m, qs, cfq, wetb, wetl, wetlu, weth, weths, YDCST, YDVEG, YDURB, &
     & cpts, csat, cair, cptsu, csatu, cairu, csnw, ZDHVEGS)
  END SUBROUTINE cy50r1_ls_vevap

  SUBROUTINE cy50r1_ls_canalb(klon, mu0, canalb_out) BIND(C, NAME="cy50r1_ls_canalb")
    INTEGER(C_INT), VALUE :: klon
    REAL(C_DOUBLE), INTENT(IN) :: mu0(klon)
    REAL(C_DOUBLE), INTENT(OUT) :: canalb_out(klon)
    TYPE(TDIM) :: YDDIM
    TYPE(TCST) :: YDCST
    TYPE(TEXC) :: YDEXC
    TYPE(TVEG) :: YDVEG
    TYPE(TFLAKE) :: YDFLAKE
    TYPE(TSOIL) :: YDSOIL
    TYPE(TURB) :: YDURB
    TYPE(TAGS) :: YDAGS

    CALL SETUP_SURF_STATE(4_JPIM, 10_JPIM, .FALSE., .FALSE., .TRUE., .TRUE., .FALSE., .TRUE., .TRUE., &
     & YDDIM, YDCST, YDEXC, YDVEG, YDFLAKE, YDSOIL, YDURB, YDAGS)
    CALL CANALB(1_JPIM, klon, YDURB, mu0, canalb_out)
  END SUBROUTINE cy50r1_ls_canalb

  SUBROUTINE cy50r1_ls_sppgust(klon, z0m, buom, ustar, u10m, v10m, gust) &
   & BIND(C, NAME="cy50r1_ls_sppgust")
    INTEGER(C_INT), VALUE :: klon
    REAL(C_DOUBLE), INTENT(IN) :: z0m(klon), buom(klon), ustar(klon), u10m(klon), v10m(klon)
    REAL(C_DOUBLE), INTENT(OUT) :: gust(klon)
    TYPE(TDIM) :: YDDIM
    TYPE(TCST) :: YDCST
    TYPE(TEXC) :: YDEXC
    TYPE(TVEG) :: YDVEG
    TYPE(TFLAKE) :: YDFLAKE
    TYPE(TSOIL) :: YDSOIL
    TYPE(TURB) :: YDURB
    TYPE(TAGS) :: YDAGS

    CALL SETUP_SURF_STATE(4_JPIM, 10_JPIM, .FALSE., .FALSE., .TRUE., .TRUE., .FALSE., .TRUE., .TRUE., &
     & YDDIM, YDCST, YDEXC, YDVEG, YDFLAKE, YDSOIL, YDURB, YDAGS)
    CALL SPPGUST(1_JPIM, klon, klon, z0m, buom, ustar, u10m, v10m, YDCST, YDEXC, gust)
  END SUBROUTINE cy50r1_ls_sppgust

END MODULE CY50R1_LS_BRIDGE
