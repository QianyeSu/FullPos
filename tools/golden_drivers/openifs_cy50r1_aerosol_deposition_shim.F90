! Sanitized OpenIFS CY50R1 compatibility stubs and C-ABI wrappers for
! stateless EQSAM4clim and aerosol/gas dry + gravitational deposition golden
! reference generation.
!
! Upstream reference snapshot:
!   https://github.com/Adehill/openifs
!   commit 19586bc5de41a2713a6f112bae071336b8792e0d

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

MODULE YOMLUN
  USE PARKIND1, ONLY : JPIM
  IMPLICIT NONE
  INTEGER(KIND=JPIM) :: NULOUT = 6
  INTEGER(KIND=JPIM) :: NULERR = 0
END MODULE YOMLUN

SUBROUTINE ABOR1(CDTEXT)
  CHARACTER(LEN=*), INTENT(IN) :: CDTEXT
  WRITE (0, "(A)") TRIM(CDTEXT)
  ERROR STOP 1
END SUBROUTINE ABOR1

MODULE YOMCST
  USE PARKIND1, ONLY : JPRB
  IMPLICIT NONE
  REAL(KIND=JPRB), PARAMETER :: RPI = 3.14159265358979323846_JPRB
  REAL(KIND=JPRB), PARAMETER :: RG = 9.80665_JPRB
  REAL(KIND=JPRB), PARAMETER :: RKBOL = 1.380658E-23_JPRB
  REAL(KIND=JPRB), PARAMETER :: RNAVO = 6.0221367E+23_JPRB
  REAL(KIND=JPRB), PARAMETER :: R = RNAVO * RKBOL
  REAL(KIND=JPRB), PARAMETER :: RMD = 28.9644_JPRB
  REAL(KIND=JPRB), PARAMETER :: RD = 1000.0_JPRB * R / RMD
END MODULE YOMCST

MODULE YOMRIP0
  USE PARKIND1, ONLY : JPIM
  IMPLICIT NONE
  INTEGER(KIND=JPIM) :: NINDAT = 20200615_JPIM
END MODULE YOMRIP0

MODULE YOMCOMPO
  IMPLICIT NONE
  TYPE :: TCOMPO
    LOGICAL :: LAERSOA = .TRUE.
    LOGICAL :: LAERSOA_COUPLED = .TRUE.
  END TYPE TCOMPO
END MODULE YOMCOMPO

MODULE TYPE_MODEL
  USE PARKIND1, ONLY : JPIM, JPRB
  USE DRYDEP_PAR, ONLY : TDRYDEP
  USE YOEAERATM, ONLY : TEAERATM
  USE YOEAERSNK, ONLY : TEAERSNK
  IMPLICIT NONE

  TYPE :: TYPE_GFL_COMP
    CHARACTER(LEN=16) :: CNAME = "                "
    INTEGER(KIND=JPIM) :: IGRIBDV = 0_JPIM
    REAL(KIND=JPRB) :: RMOLMASS = 0.0_JPRB
  END TYPE TYPE_GFL_COMP

  TYPE :: TYPE_GFL
    INTEGER(KIND=JPIM) :: NCHEM = 0_JPIM
    INTEGER(KIND=JPIM) :: NAERO = 0_JPIM
    INTEGER(KIND=JPIM) :: NACTAERO = 0_JPIM
    INTEGER(KIND=JPIM) :: NGHG = 0_JPIM
    TYPE(TYPE_GFL_COMP), ALLOCATABLE :: YCHEM(:)
  END TYPE TYPE_GFL

  TYPE :: TCHEM
    INTEGER(KIND=JPIM) :: KCHEM_DRYDEP = 2_JPIM
  END TYPE TCHEM

  TYPE :: MODEL_GCONF
    TYPE(TYPE_GFL) :: YGFL
  END TYPE MODEL_GCONF

  TYPE :: MODEL_CHEM
    TYPE(TDRYDEP) :: YRDRYDEP
    TYPE(TCHEM) :: YRCHEM
  END TYPE MODEL_CHEM

  TYPE :: MODEL_PHY_AER
    TYPE(TEAERSNK) :: YREAERSNK
  END TYPE MODEL_PHY_AER

  TYPE :: MODEL_PHY_RAD
    TYPE(TEAERATM) :: YREAERATM
  END TYPE MODEL_PHY_RAD

  TYPE :: MODEL
    TYPE(MODEL_GCONF) :: YRML_GCONF
    TYPE(MODEL_CHEM) :: YRML_CHEM
    TYPE(MODEL_PHY_AER) :: YRML_PHY_AER
    TYPE(MODEL_PHY_RAD) :: YRML_PHY_RAD
  END TYPE MODEL
END MODULE TYPE_MODEL

! === SPLIT_CY50R1_AERDEP_WRAPPERS ===

MODULE CY50R1_AERDEP_WRAPPERS
  USE ISO_C_BINDING, ONLY : C_CHAR, C_DOUBLE, C_INT
  USE PARKIND1, ONLY : JPIM, JPRB
  IMPLICIT NONE

CONTAINS

  SUBROUTINE INIT_DEFAULT_AER_STATE(YDEAERSNK, YDEAERATM, YDCOMPO)
    USE YOEAERATM, ONLY : TEAERATM
    USE YOEAERSNK, ONLY : TEAERSNK
    USE YOMCOMPO, ONLY : TCOMPO
    TYPE(TEAERSNK), INTENT(INOUT) :: YDEAERSNK
    TYPE(TEAERATM), INTENT(INOUT) :: YDEAERATM
    TYPE(TCOMPO), INTENT(INOUT) :: YDCOMPO

    YDCOMPO%LAERSOA = .TRUE.
    YDCOMPO%LAERSOA_COUPLED = .TRUE.

    YDEAERATM%LAERDUST_NEWBIN = .FALSE.
    YDEAERATM%LSEASALT_RH80 = .TRUE.
    YDEAERATM%RAERDUST_REBOUND = 0.0_JPRB

    YDEAERSNK%NDRYDEPVEL_DYN = 0_JPIM
    YDEAERSNK%RRHTAB = (/ &
      & 0._JPRB, 10._JPRB, 20._JPRB, 30._JPRB, 40._JPRB, 50._JPRB, &
      & 60._JPRB, 70._JPRB, 80._JPRB, 85._JPRB, 90._JPRB, 95._JPRB /)
    YDEAERSNK%RSSGROWTH_RHTAB = (/ &
      & 1._JPRB, 1._JPRB, 1._JPRB, 1._JPRB, 1.442_JPRB, 1.555_JPRB, &
      & 1.666_JPRB, 1.799_JPRB, 1.988_JPRB, 2.131_JPRB, 2.361_JPRB, 2.876_JPRB /)
    YDEAERSNK%RSSDENS_RHTAB = (/ &
      & 2160._JPRB, 2160._JPRB, 2160._JPRB, 2160._JPRB, 1451.6_JPRB, 1367.9_JPRB, &
      & 1302.9_JPRB, 1243.2_JPRB, 1182.7_JPRB, 1149.5_JPRB, 1111.6_JPRB, 1063.1_JPRB /)
    YDEAERSNK%RSOAAGROWTH_RHTAB = (/ &
      & 1.00_JPRB, 1.00_JPRB, 1.05_JPRB, 1.10_JPRB, 1.115_JPRB, 1.12_JPRB, &
      & 1.125_JPRB, 1.13_JPRB, 1.145_JPRB, 1.155_JPRB, 1.17_JPRB, 1.18_JPRB /)
    YDEAERSNK%RSOABGROWTH_RHTAB = (/ &
      & 1.00_JPRB, 1.00_JPRB, 1.05_JPRB, 1.10_JPRB, 1.15_JPRB, 1.2_JPRB, &
      & 1.21_JPRB, 1.24_JPRB, 1.129_JPRB, 1.135_JPRB, 1.46_JPRB, 1.47_JPRB /)
    YDEAERSNK%RSO4GROWTH_RHTAB = (/ &
      & 1.00_JPRB, 1.00_JPRB, 1.00_JPRB, 1.00_JPRB, 1.169_JPRB, 1.220_JPRB, &
      & 1.282_JPRB, 1.363_JPRB, 1.485_JPRB, 1.581_JPRB, 1.732_JPRB, 2.085_JPRB /)
    YDEAERSNK%ROMGROWTH_RHTAB = (/ &
      & 1.00_JPRB, 1.00_JPRB, 1.05_JPRB, 1.150_JPRB, 1.120_JPRB, 1.1300_JPRB, &
      & 1.1400_JPRB, 1.1500_JPRB, 1.1800_JPRB, 1.200_JPRB, 1.2500_JPRB, 1.400_JPRB /)
    YDEAERSNK%RDDGROWTH_RHTAB = (/ &
      & 1.00_JPRB, 1.008_JPRB, 1.016_JPRB, 1.024_JPRB, 1.032_JPRB, 1.038_JPRB, &
      & 1.046_JPRB, 1.054_JPRB, 1.062_JPRB, 1.066_JPRB, 1.07_JPRB, 1.074_JPRB /)
    YDEAERSNK%RNI1GROWTH_RHTAB = (/ &
      & 1.00_JPRB, 1.00_JPRB, 1.00_JPRB, 1.00_JPRB, 1.0_JPRB, 1.05_JPRB, &
      & 1.1_JPRB, 1.150_JPRB, 1.26_JPRB, 1.400_JPRB, 1.600_JPRB, 1.900_JPRB /)
    YDEAERSNK%RNI2GROWTH_RHTAB = (/ &
      & 1.00_JPRB, 1.00_JPRB, 1.03_JPRB, 1.05_JPRB, 1.08_JPRB, 1.1_JPRB, &
      & 1.15_JPRB, 1.2_JPRB, 1.37_JPRB, 1.500_JPRB, 1.7900_JPRB, 2.00_JPRB /)
    YDEAERSNK%RAMGROWTH_RHTAB = (/ &
      & 1.00_JPRB, 1.00_JPRB, 1.00_JPRB, 1.00_JPRB, 1.00_JPRB, 1.00_JPRB, &
      & 1.00_JPRB, 1.31_JPRB, 1.43_JPRB, 1.57_JPRB, 1.8_JPRB, 1.9_JPRB /)

    YDEAERSNK%RHO_WAT = 1000.0_JPRB
    YDEAERSNK%RRHO_AM = 1760.0_JPRB
    YDEAERSNK%RRHO_NI(1:2) = (/ 1730.0_JPRB, 2260.0_JPRB /)
    YDEAERSNK%RRHO_OM = 1800.0_JPRB
    YDEAERSNK%RRHO_BC = 1000.0_JPRB
    YDEAERSNK%RRHO_SO4 = 1760.0_JPRB
    YDEAERSNK%RRHO_SOA = 1800.0_JPRB
    YDEAERSNK%RRHO_ASH = 2700.0_JPRB
    YDEAERSNK%RRHO_DD(1:3) = (/ 2600.0_JPRB, 2600.0_JPRB, 2600.0_JPRB /)
    YDEAERSNK%RRHO_SS(1:3) = (/ 1182.7_JPRB, 1182.7_JPRB, 1182.7_JPRB /)

    YDEAERSNK%RMMD_NI(1:2) = (/ 0.352_JPRB, 2.58_JPRB /)
    YDEAERSNK%RMMD_OM = 0.312_JPRB
    YDEAERSNK%RMMD_AM = 0.352_JPRB
    YDEAERSNK%RMMD_BC = 0.288_JPRB
    YDEAERSNK%RMMD_SOA = 0.312_JPRB
    YDEAERSNK%RMMD_SO4 = 0.352_JPRB
    YDEAERSNK%RMMD_ASH = 1.41_JPRB
    YDEAERSNK%RMMD_DD(1:3) = (/ 0.51_JPRB, 1.41_JPRB, 5.06_JPRB /)
    YDEAERSNK%RMMD_SS(1:3) = (/ 0.68_JPRB, 2.58_JPRB, 12.92_JPRB /)
  END SUBROUTINE INIT_DEFAULT_AER_STATE

  SUBROUTINE TO_FORTRAN_SPECIES(clen, cbuf, out_str)
    INTEGER(C_INT), INTENT(IN) :: clen
    CHARACTER(KIND=C_CHAR), DIMENSION(*), INTENT(IN) :: cbuf
    CHARACTER(LEN=16), INTENT(OUT) :: out_str
    INTEGER :: i, n
    out_str = "                "
    n = MIN(INT(clen), 16)
    DO i = 1, n
      out_str(i:i) = cbuf(i)
    END DO
  END SUBROUTINE TO_FORTRAN_SPECIES

  SUBROUTINE cy50r1_aer_eqsam4clim_c( &
      & xpp, xtt, xrh, plp, prp, dd, &
      & xwh2o_io, xypa_io, xyps_io, xyma_io, xyms_io, xyg_io, leqskip_io, &
      & xad, xspm, xapm, xpms, xpmt, xrho, xvol, xph, xhp, xgf, &
      & xno3_2na, xno3_2ca, xno3_2oth, xaerph, xcloudph, xrainph, xaerwat) &
      & BIND(C, NAME="cy50r1_aer_eqsam4clim_c")
    REAL(C_DOUBLE), VALUE, INTENT(IN) :: xpp, xtt, xrh, plp, prp, dd
    REAL(C_DOUBLE), INTENT(INOUT) :: xwh2o_io
    REAL(C_DOUBLE), DIMENSION(5), INTENT(INOUT) :: xypa_io, xyps_io
    REAL(C_DOUBLE), DIMENSION(4), INTENT(INOUT) :: xyma_io, xyms_io, xyg_io
    INTEGER(C_INT), INTENT(INOUT) :: leqskip_io
    REAL(C_DOUBLE), INTENT(OUT) :: xad, xspm, xapm, xpms, xpmt, xrho, xvol, xph, xhp, xgf
    REAL(C_DOUBLE), INTENT(OUT) :: xno3_2na, xno3_2ca, xno3_2oth, xaerph, xcloudph, xrainph, xaerwat

    REAL(KIND=JPRB) :: wh2o, ypa(5), yps(5), yma(4), yms(4), yg(4)
    REAL(KIND=JPRB) :: ad, spm, apm, pms, pmt, rho, vol, ph, hp, gf
    REAL(KIND=JPRB) :: n2na, n2ca, n2oth, aph, cph, rph, awat
    LOGICAL :: lskip

    wh2o = REAL(xwh2o_io, KIND=JPRB)
    ypa = REAL(xypa_io, KIND=JPRB)
    yps = REAL(xyps_io, KIND=JPRB)
    yma = REAL(xyma_io, KIND=JPRB)
    yms = REAL(xyms_io, KIND=JPRB)
    yg = REAL(xyg_io, KIND=JPRB)
    lskip = (leqskip_io /= 0_C_INT)
    ad = 0.0_JPRB
    spm = 0.0_JPRB
    apm = 0.0_JPRB
    pms = 0.0_JPRB
    pmt = 0.0_JPRB
    rho = 0.0_JPRB
    vol = 0.0_JPRB
    ph = 0.0_JPRB
    hp = 0.0_JPRB
    gf = 0.0_JPRB
    n2na = 0.0_JPRB
    n2ca = 0.0_JPRB
    n2oth = 0.0_JPRB
    aph = 0.0_JPRB
    cph = 0.0_JPRB
    rph = 0.0_JPRB
    awat = 0.0_JPRB

    CALL AER_EQSAM4CLIM( &
      & REAL(xpp, KIND=JPRB), REAL(xtt, KIND=JPRB), REAL(xrh, KIND=JPRB), ad, &
      & REAL(plp, KIND=JPRB), REAL(prp, KIND=JPRB), &
      & spm, apm, pms, pmt, rho, vol, ph, hp, gf, &
      & wh2o, ypa, yps, yma, yms, yg, REAL(dd, KIND=JPRB), lskip, &
      & n2na, n2ca, n2oth, aph, cph, rph, awat)

    xwh2o_io = REAL(wh2o, KIND=C_DOUBLE)
    xypa_io = REAL(ypa, KIND=C_DOUBLE)
    xyps_io = REAL(yps, KIND=C_DOUBLE)
    xyma_io = REAL(yma, KIND=C_DOUBLE)
    xyms_io = REAL(yms, KIND=C_DOUBLE)
    xyg_io = REAL(yg, KIND=C_DOUBLE)
    leqskip_io = MERGE(1_C_INT, 0_C_INT, lskip)

    xad = REAL(ad, KIND=C_DOUBLE)
    xspm = REAL(spm, KIND=C_DOUBLE)
    xapm = REAL(apm, KIND=C_DOUBLE)
    xpms = REAL(pms, KIND=C_DOUBLE)
    xpmt = REAL(pmt, KIND=C_DOUBLE)
    xrho = REAL(rho, KIND=C_DOUBLE)
    xvol = REAL(vol, KIND=C_DOUBLE)
    xph = REAL(ph, KIND=C_DOUBLE)
    xhp = REAL(hp, KIND=C_DOUBLE)
    xgf = REAL(gf, KIND=C_DOUBLE)
    xno3_2na = REAL(n2na, KIND=C_DOUBLE)
    xno3_2ca = REAL(n2ca, KIND=C_DOUBLE)
    xno3_2oth = REAL(n2oth, KIND=C_DOUBLE)
    xaerph = REAL(aph, KIND=C_DOUBLE)
    xcloudph = REAL(cph, KIND=C_DOUBLE)
    xrainph = REAL(rph, KIND=C_DOUBLE)
    xaerwat = REAL(awat, KIND=C_DOUBLE)
  END SUBROUTINE cy50r1_aer_eqsam4clim_c

  SUBROUTINE cy50r1_aer_eqsam4clim_ifs_c( &
      & klon, klev, klevtrop, ptsphy, &
      & prsf1, pso4, pno3_1, pno3_2, pnh4ok, pnh3, phno3, &
      & pdust1, pdust2, pdust3, pom1, pom2, pbc1, pbc2, psoa1, psoa2, &
      & pss1, pss2, pss3, prho, pdz, prhcl, pt, pdp, pfrac_ca1, pfrac_ca2, &
      & plp, pip, pflxr, pflxs, pflxrc, pflxsc, pap, pprcov, &
      & ptno3_1, ptno3_2, ptnh4, pthno3, ptnh3, pfno3_1, pfno3_2, pfnh4, &
      & paerph, pcloudph, prainph, paerwat, pad) &
      & BIND(C, NAME="cy50r1_aer_eqsam4clim_ifs_c")
    USE YOEAERATM, ONLY : TEAERATM
    USE YOEAERSNK, ONLY : TEAERSNK
    USE YOMCOMPO, ONLY : TCOMPO

    INTEGER(C_INT), VALUE, INTENT(IN) :: klon, klev
    INTEGER(C_INT), DIMENSION(klon), INTENT(IN) :: klevtrop
    REAL(C_DOUBLE), VALUE, INTENT(IN) :: ptsphy
    REAL(C_DOUBLE), DIMENSION(klon, klev), INTENT(IN) :: &
      & prsf1, pso4, pno3_1, pno3_2, pnh4ok, pnh3, phno3, &
      & pdust1, pdust2, pdust3, pom1, pom2, pbc1, pbc2, psoa1, psoa2, &
      & pss1, pss2, pss3, prho, pdz, prhcl, pt, pdp, plp, pip, pap, pprcov
    REAL(C_DOUBLE), DIMENSION(klon), INTENT(IN) :: pfrac_ca1, pfrac_ca2
    REAL(C_DOUBLE), DIMENSION(klon, klev + 1), INTENT(IN) :: pflxr, pflxs, pflxrc, pflxsc
    REAL(C_DOUBLE), DIMENSION(klon, klev), INTENT(OUT) :: ptno3_1, ptno3_2, ptnh4, pthno3, ptnh3, paerwat
    REAL(C_DOUBLE), DIMENSION(klon), INTENT(OUT) :: pfno3_1, pfno3_2, pfnh4, pad
    REAL(C_DOUBLE), DIMENSION(klon, klev), INTENT(INOUT) :: paerph, pcloudph, prainph

    TYPE(TEAERSNK) :: ydeaersnk
    TYPE(TEAERATM) :: ydeaeratm
    TYPE(TCOMPO) :: ydcompo
    INTEGER(KIND=JPIM) :: iklon, iklev
    INTEGER(KIND=JPIM), ALLOCATABLE :: iklevtrop(:)
    REAL(KIND=JPRB), ALLOCATABLE, DIMENSION(:, :) :: &
      & zrsf1, zso4, zno3_1, zno3_2, znh4ok, znh3, zhno3, &
      & zdust1, zdust2, zdust3, zom1, zom2, zbc1, zbc2, zsoa1, zsoa2, &
      & zss1, zss2, zss3, zrho, zdz, zrhcl, zt, zdp, zlp, zip, zap, zprcov, &
      & zflxr, zflxs, zflxrc, zflxsc, ztno3_1, ztno3_2, ztnh4, zthno3, ztnh3, &
      & zaerph, zcloudph, zrainph, zaerwat
    REAL(KIND=JPRB), ALLOCATABLE, DIMENSION(:) :: zfc1, zfc2, zfno3_1, zfno3_2, zfnh4, zad

    CALL INIT_DEFAULT_AER_STATE(ydeaersnk, ydeaeratm, ydcompo)
    iklon = INT(klon, KIND=JPIM)
    iklev = INT(klev, KIND=JPIM)

    ALLOCATE(iklevtrop(iklon), zfc1(iklon), zfc2(iklon), zfno3_1(iklon), zfno3_2(iklon), zfnh4(iklon), zad(iklon))
    ALLOCATE(zrsf1(iklon, iklev), zso4(iklon, iklev), zno3_1(iklon, iklev), zno3_2(iklon, iklev))
    ALLOCATE(znh4ok(iklon, iklev), znh3(iklon, iklev), zhno3(iklon, iklev))
    ALLOCATE(zdust1(iklon, iklev), zdust2(iklon, iklev), zdust3(iklon, iklev))
    ALLOCATE(zom1(iklon, iklev), zom2(iklon, iklev), zbc1(iklon, iklev), zbc2(iklon, iklev))
    ALLOCATE(zsoa1(iklon, iklev), zsoa2(iklon, iklev), zss1(iklon, iklev), zss2(iklon, iklev), zss3(iklon, iklev))
    ALLOCATE(zrho(iklon, iklev), zdz(iklon, iklev), zrhcl(iklon, iklev), zt(iklon, iklev), zdp(iklon, iklev))
    ALLOCATE(zlp(iklon, iklev), zip(iklon, iklev), zap(iklon, iklev), zprcov(iklon, iklev))
    ALLOCATE(zflxr(iklon, iklev + 1), zflxs(iklon, iklev + 1), zflxrc(iklon, iklev + 1), zflxsc(iklon, iklev + 1))
    ALLOCATE(ztno3_1(iklon, iklev), ztno3_2(iklon, iklev), ztnh4(iklon, iklev), zthno3(iklon, iklev), ztnh3(iklon, iklev))
    ALLOCATE(zaerph(iklon, iklev), zcloudph(iklon, iklev), zrainph(iklon, iklev), zaerwat(iklon, iklev))

    iklevtrop = INT(klevtrop, KIND=JPIM)
    zrsf1 = REAL(prsf1, KIND=JPRB)
    zso4 = REAL(pso4, KIND=JPRB)
    zno3_1 = REAL(pno3_1, KIND=JPRB)
    zno3_2 = REAL(pno3_2, KIND=JPRB)
    znh4ok = REAL(pnh4ok, KIND=JPRB)
    znh3 = REAL(pnh3, KIND=JPRB)
    zhno3 = REAL(phno3, KIND=JPRB)
    zdust1 = REAL(pdust1, KIND=JPRB)
    zdust2 = REAL(pdust2, KIND=JPRB)
    zdust3 = REAL(pdust3, KIND=JPRB)
    zom1 = REAL(pom1, KIND=JPRB)
    zom2 = REAL(pom2, KIND=JPRB)
    zbc1 = REAL(pbc1, KIND=JPRB)
    zbc2 = REAL(pbc2, KIND=JPRB)
    zsoa1 = REAL(psoa1, KIND=JPRB)
    zsoa2 = REAL(psoa2, KIND=JPRB)
    zss1 = REAL(pss1, KIND=JPRB)
    zss2 = REAL(pss2, KIND=JPRB)
    zss3 = REAL(pss3, KIND=JPRB)
    zrho = REAL(prho, KIND=JPRB)
    zdz = REAL(pdz, KIND=JPRB)
    zrhcl = REAL(prhcl, KIND=JPRB)
    zt = REAL(pt, KIND=JPRB)
    zdp = REAL(pdp, KIND=JPRB)
    zfc1 = REAL(pfrac_ca1, KIND=JPRB)
    zfc2 = REAL(pfrac_ca2, KIND=JPRB)
    zlp = REAL(plp, KIND=JPRB)
    zip = REAL(pip, KIND=JPRB)
    zflxr = REAL(pflxr, KIND=JPRB)
    zflxs = REAL(pflxs, KIND=JPRB)
    zflxrc = REAL(pflxrc, KIND=JPRB)
    zflxsc = REAL(pflxsc, KIND=JPRB)
    zap = REAL(pap, KIND=JPRB)
    zprcov = REAL(pprcov, KIND=JPRB)
    zaerph = REAL(paerph, KIND=JPRB)
    zcloudph = REAL(pcloudph, KIND=JPRB)
    zrainph = REAL(prainph, KIND=JPRB)

    CALL AER_EQSAM4CLIM_IFS( &
      & ydeaersnk, ydeaeratm, ydcompo, 1_JPIM, iklon, iklon, iklev, iklevtrop, zrsf1, &
      & zso4, zno3_1, zno3_2, znh4ok, znh3, zhno3, zdust1, zdust2, zdust3, &
      & zom1, zom2, zbc1, zbc2, zsoa1, zsoa2, &
      & zss1, zss2, zss3, zrho, zdz, zrhcl, zt, zdp, REAL(ptsphy, KIND=JPRB), zfc1, zfc2, &
      & zlp, zip, zflxr, zflxs, zflxrc, zflxsc, zap, zprcov, &
      & ztno3_1, ztno3_2, ztnh4, zthno3, ztnh3, zfno3_1, zfno3_2, zfnh4, &
      & zaerph, zcloudph, zrainph, zaerwat, zad)

    ptno3_1 = REAL(ztno3_1, KIND=C_DOUBLE)
    ptno3_2 = REAL(ztno3_2, KIND=C_DOUBLE)
    ptnh4 = REAL(ztnh4, KIND=C_DOUBLE)
    pthno3 = REAL(zthno3, KIND=C_DOUBLE)
    ptnh3 = REAL(ztnh3, KIND=C_DOUBLE)
    pfno3_1 = REAL(zfno3_1, KIND=C_DOUBLE)
    pfno3_2 = REAL(zfno3_2, KIND=C_DOUBLE)
    pfnh4 = REAL(zfnh4, KIND=C_DOUBLE)
    paerph = REAL(zaerph, KIND=C_DOUBLE)
    pcloudph = REAL(zcloudph, KIND=C_DOUBLE)
    prainph = REAL(zrainph, KIND=C_DOUBLE)
    paerwat = REAL(zaerwat, KIND=C_DOUBLE)
    pad = REAL(zad, KIND=C_DOUBLE)
  END SUBROUTINE cy50r1_aer_eqsam4clim_ifs_c

  SUBROUTINE cy50r1_aer_vgrav_c(kik, pdp, psigma, pdvisc, pmfpa, prhop, pvgrav) &
      & BIND(C, NAME="cy50r1_aer_vgrav_c")
    INTEGER(C_INT), VALUE, INTENT(IN) :: kik
    REAL(C_DOUBLE), VALUE, INTENT(IN) :: pdp, psigma, pdvisc, pmfpa, prhop
    REAL(C_DOUBLE), INTENT(OUT) :: pvgrav
    REAL(KIND=JPRB) :: zvgrav
    CALL AER_VGRAV(INT(kik, KIND=JPIM), REAL(pdp, KIND=JPRB), REAL(psigma, KIND=JPRB), &
      & REAL(pdvisc, KIND=JPRB), REAL(pmfpa, KIND=JPRB), REAL(prhop, KIND=JPRB), zvgrav)
    pvgrav = REAL(zvgrav, KIND=C_DOUBLE)
  END SUBROUTINE cy50r1_aer_vgrav_c

  SUBROUTINE cy50r1_aer_drydepvel_c( &
      & kscheme, kseason_we, kveg_ifs, kveg_zh, plai, &
      & prhop, pwetd, psigma, pz0m, pustr, pt, prho, pdust_rebound, pvres) &
      & BIND(C, NAME="cy50r1_aer_drydepvel_c")
    INTEGER(C_INT), VALUE, INTENT(IN) :: kscheme, kseason_we, kveg_ifs, kveg_zh
    REAL(C_DOUBLE), VALUE, INTENT(IN) :: plai, prhop, pwetd, psigma, pz0m, pustr, pt, prho, pdust_rebound
    REAL(C_DOUBLE), INTENT(OUT) :: pvres
    REAL(KIND=JPRB) :: zvres
    IF (kscheme == 1_C_INT) THEN
      CALL AER_DRYDEPVEL(INT(kseason_we, KIND=JPIM), INT(kveg_zh, KIND=JPIM), &
        & REAL(prhop, KIND=JPRB), REAL(pwetd, KIND=JPRB), REAL(psigma, KIND=JPRB), &
        & REAL(pz0m, KIND=JPRB), REAL(pustr, KIND=JPRB), REAL(pt, KIND=JPRB), &
        & REAL(prho, KIND=JPRB), REAL(pdust_rebound, KIND=JPRB), zvres)
    ELSE IF (kscheme == 2_C_INT) THEN
      CALL AER_DRYDEPVELZH14(INT(kseason_we, KIND=JPIM), INT(kveg_ifs, KIND=JPIM), INT(kveg_zh, KIND=JPIM), &
        & REAL(plai, KIND=JPRB), REAL(pwetd, KIND=JPRB), REAL(psigma, KIND=JPRB), &
        & REAL(prho, KIND=JPRB), REAL(pz0m, KIND=JPRB), REAL(pustr, KIND=JPRB), &
        & REAL(pt, KIND=JPRB), REAL(pdust_rebound, KIND=JPRB), zvres)
    ELSE IF (kscheme == 3_C_INT) THEN
      CALL AER_DRYDEPVELEM20(INT(kseason_we, KIND=JPIM), INT(kveg_zh, KIND=JPIM), &
        & REAL(prhop, KIND=JPRB), REAL(pwetd, KIND=JPRB), REAL(psigma, KIND=JPRB), &
        & REAL(pz0m, KIND=JPRB), REAL(pustr, KIND=JPRB), REAL(pt, KIND=JPRB), &
        & REAL(prho, KIND=JPRB), zvres)
    ELSE
      CALL ABOR1("cy50r1_aer_drydepvel_c: invalid kscheme")
    END IF
    pvres = REAL(zvres, KIND=C_DOUBLE)
  END SUBROUTINE cy50r1_aer_drydepvel_c

  SUBROUTINE cy50r1_ddr_season_c(kscheme, klon, kmonth, kday, plat, ktile, kveg_ifs, kseason, kveg_out) &
      & BIND(C, NAME="cy50r1_ddr_season_c")
    INTEGER(C_INT), VALUE, INTENT(IN) :: kscheme, klon, kmonth, kday
    REAL(C_DOUBLE), DIMENSION(klon), INTENT(IN) :: plat
    INTEGER(C_INT), DIMENSION(klon), INTENT(IN) :: ktile, kveg_ifs
    INTEGER(C_INT), DIMENSION(klon), INTENT(OUT) :: kseason, kveg_out
    INTEGER(KIND=JPIM) :: iklon, imonth, iday, jl
    INTEGER(KIND=JPIM), ALLOCATABLE :: itile(:), iveg(:), isea(:), iout(:)
    REAL(KIND=JPRB), ALLOCATABLE :: zlat(:)

    iklon = INT(klon, KIND=JPIM)
    imonth = INT(kmonth, KIND=JPIM)
    iday = INT(kday, KIND=JPIM)
    ALLOCATE(zlat(iklon), itile(iklon), iveg(iklon), isea(iklon), iout(iklon))
    zlat = REAL(plat, KIND=JPRB)
    itile = INT(ktile, KIND=JPIM)
    iveg = INT(kveg_ifs, KIND=JPIM)
    IF (kscheme == 1_C_INT) THEN
      CALL DDR_WE_SEASON(1_JPIM, iklon, iklon, imonth, zlat, itile, iveg, isea, iout)
    ELSE IF (kscheme == 2_C_INT) THEN
      CALL DDR_ZH_SEASON(1_JPIM, iklon, iklon, imonth, iday, zlat, itile, iveg, isea, iout)
    ELSE IF (kscheme == 3_C_INT) THEN
      DO jl = 1, iklon
        CALL DDR_ZH_SEASONONE(imonth, zlat(jl), itile(jl), iveg(jl), isea(jl), iout(jl))
      END DO
    ELSE
      CALL ABOR1("cy50r1_ddr_season_c: invalid kscheme")
    END IF
    kseason = INT(isea, KIND=C_INT)
    kveg_out = INT(iout, KIND=C_INT)
  END SUBROUTINE cy50r1_ddr_season_c

  SUBROUTINE cy50r1_ddr_laminar_res_c(kscheme, klon, pustar, pxdm, pts, press, pxm, pwrb) &
      & BIND(C, NAME="cy50r1_ddr_laminar_res_c")
    INTEGER(C_INT), VALUE, INTENT(IN) :: kscheme, klon
    REAL(C_DOUBLE), DIMENSION(klon), INTENT(IN) :: pustar, pxdm, pts, press, pxm
    REAL(C_DOUBLE), DIMENSION(klon), INTENT(OUT) :: pwrb
    INTEGER(KIND=JPIM) :: iklon, jl
    REAL(KIND=JPRB), ALLOCATABLE :: zustar(:), zwrb(:)
    REAL(KIND=JPRB) :: zv

    iklon = INT(klon, KIND=JPIM)
    ALLOCATE(zustar(iklon), zwrb(iklon))
    zustar = REAL(pustar, KIND=JPRB)
    IF (kscheme == 1_C_INT) THEN
      ! DDR_LAMINAR_RES accepts scalar PXDIMO; iterate to support per-element ratios.
      DO jl = 1, iklon
        CALL DDR_LAMINAR_RES(1_JPIM, 1_JPIM, 1_JPIM, zustar(jl:jl), REAL(pxdm(jl), KIND=JPRB), zwrb(jl:jl))
      END DO
    ELSE IF (kscheme == 2_C_INT) THEN
      DO jl = 1, iklon
        CALL DDR_LAMINAR_RES_GC(REAL(pts(jl), KIND=JPRB), REAL(press(jl), KIND=JPRB), &
          & REAL(pxm(jl), KIND=JPRB), zustar(jl), REAL(pxdm(jl), KIND=JPRB), zv)
        zwrb(jl) = zv
      END DO
    ELSE
      CALL ABOR1("cy50r1_ddr_laminar_res_c: invalid kscheme")
    END IF
    pwrb = REAL(zwrb, KIND=C_DOUBLE)
  END SUBROUTINE cy50r1_ddr_laminar_res_c

  SUBROUTINE cy50r1_ddr_surf_res_c( &
      & kscheme, kchem_drydep, klon, kspecies_len, cspecies, &
      & xchen, xchenxp, xdimo, xcf0, pcsza, pxmw, press, &
      & pts, pitm, pfrso, prsto, ktile, ktile_nowet, kseason_we, kveg, plai, pwrc) &
      & BIND(C, NAME="cy50r1_ddr_surf_res_c")
    INTEGER(C_INT), VALUE, INTENT(IN) :: kscheme, kchem_drydep, klon, kspecies_len
    CHARACTER(KIND=C_CHAR), DIMENSION(*), INTENT(IN) :: cspecies
    REAL(C_DOUBLE), VALUE, INTENT(IN) :: xchen, xchenxp, xdimo, xcf0, pxmw
    REAL(C_DOUBLE), DIMENSION(klon), INTENT(IN) :: pts, pitm, pfrso, prsto, plai, pcsza, press
    INTEGER(C_INT), DIMENSION(klon), INTENT(IN) :: ktile, ktile_nowet, kseason_we, kveg
    REAL(C_DOUBLE), DIMENSION(klon), INTENT(OUT) :: pwrc

    CHARACTER(LEN=16) :: spec_name
    INTEGER(KIND=JPIM) :: iklon, jl
    REAL(KIND=JPRB), ALLOCATABLE :: zts(:), zitm(:), zfso(:), zrsto(:), zwrc(:)
    INTEGER(KIND=JPIM), ALLOCATABLE :: itile(:), itnw(:), isea(:), iveg(:)
    REAL(KIND=JPRB) :: zout

    CALL TO_FORTRAN_SPECIES(kspecies_len, cspecies, spec_name)
    iklon = INT(klon, KIND=JPIM)
    ALLOCATE(zts(iklon), zitm(iklon), zfso(iklon), zrsto(iklon), zwrc(iklon))
    ALLOCATE(itile(iklon), itnw(iklon), isea(iklon), iveg(iklon))
    zts = REAL(pts, KIND=JPRB)
    zitm = REAL(pitm, KIND=JPRB)
    zfso = REAL(pfrso, KIND=JPRB)
    zrsto = REAL(prsto, KIND=JPRB)
    itile = INT(ktile, KIND=JPIM)
    itnw = INT(ktile_nowet, KIND=JPIM)
    isea = INT(kseason_we, KIND=JPIM)
    iveg = INT(kveg, KIND=JPIM)

    IF (kscheme == 1_C_INT) THEN
      CALL DDR_SURF_RES1(1_JPIM, iklon, iklon, zts, zitm, zfso, zrsto, itile, itnw, isea, iveg, &
        & spec_name, REAL(xchen, KIND=JPRB), REAL(xchenxp, KIND=JPRB), REAL(xdimo, KIND=JPRB), &
        & REAL(xcf0, KIND=JPRB), zwrc)
    ELSE IF (kscheme == 2_C_INT) THEN
      DO jl = 1, iklon
        CALL DDR_SURF_RES_GC(zts(jl), zfso(jl), zrsto(jl), itile(jl), itnw(jl), iveg(jl), &
          & REAL(plai(jl), KIND=JPRB), spec_name, REAL(xchen, KIND=JPRB), REAL(xchenxp, KIND=JPRB), &
          & REAL(xdimo, KIND=JPRB), REAL(xcf0, KIND=JPRB), zout)
        zwrc(jl) = zout
      END DO
    ELSE IF (kscheme == 3_C_INT) THEN
      DO jl = 1, iklon
        CALL DDR_SURF_RES_GC_V2(INT(kchem_drydep, KIND=JPIM), zts(jl), zfso(jl), zrsto(jl), &
          & itile(jl), itnw(jl), iveg(jl), REAL(plai(jl), KIND=JPRB), spec_name, &
          & REAL(xchen, KIND=JPRB), REAL(xchenxp, KIND=JPRB), REAL(xdimo, KIND=JPRB), REAL(xcf0, KIND=JPRB), &
          & REAL(pcsza(jl), KIND=JPRB), REAL(pxmw, KIND=JPRB), REAL(press(jl), KIND=JPRB), 0_JPIM, zout)
        zwrc(jl) = zout
      END DO
    ELSE
      CALL ABOR1("cy50r1_ddr_surf_res_c: invalid kscheme")
    END IF
    pwrc = REAL(zwrc, KIND=C_DOUBLE)
  END SUBROUTINE cy50r1_ddr_surf_res_c

  SUBROUTINE cy50r1_depvel_c( &
      & kscheme, kchem_drydep, klon, ktiles, kmonth, kspecies_len, cspecies, &
      & xchen, xchenxp, xdimo, xcf0, xmw, &
      & pfrti, pglat, pcvl, pcvh, plail, plaih, ktvl, ktvh, &
      & pcrl, pcrh, pcrhs, pts, pfrso, pkclev, pustar, prsf, pmu0, pdepvel) &
      & BIND(C, NAME="cy50r1_depvel_c")
    USE TYPE_MODEL, ONLY : MODEL
    USE YOMCOMPO, ONLY : TCOMPO
    USE YOMRIP0, ONLY : NINDAT

    INTEGER(C_INT), VALUE, INTENT(IN) :: kscheme, kchem_drydep, klon, ktiles, kmonth, kspecies_len
    CHARACTER(KIND=C_CHAR), DIMENSION(*), INTENT(IN) :: cspecies
    REAL(C_DOUBLE), VALUE, INTENT(IN) :: xchen, xchenxp, xdimo, xcf0, xmw
    REAL(C_DOUBLE), DIMENSION(klon, ktiles), INTENT(IN) :: pfrti
    REAL(C_DOUBLE), DIMENSION(klon), INTENT(IN) :: pglat, pcvl, pcvh, plail, plaih
    INTEGER(C_INT), DIMENSION(klon), INTENT(IN) :: ktvl, ktvh
    REAL(C_DOUBLE), DIMENSION(klon), INTENT(IN) :: pcrl, pcrh, pcrhs, pts, pfrso, pkclev, pustar, prsf, pmu0
    REAL(C_DOUBLE), DIMENSION(klon), INTENT(OUT) :: pdepvel

    TYPE(MODEL) :: ydmodel
    TYPE(TCOMPO) :: ydcompo
    INTEGER(KIND=JPIM) :: iklon, iktiles
    CHARACTER(LEN=16) :: spec_name
    REAL(KIND=JPRB), ALLOCATABLE :: &
      & zfrti(:, :), zraqti(:, :), zhflux(:, :), zdepclim(:, :), zdepvel(:, :), &
      & zglat(:), zcvl(:), zcvh(:), zlail(:), zlaih(:), &
      & zcrb(:), zcrl(:), zcrlu(:), zcrh(:), zcrhs(:), &
      & zts(:), zt2m(:), zd2m(:), zrsf(:), zsns(:), zfrso(:), zkclev(:), zustar(:), zustargust(:), zz0m(:), &
      & zmu0(:), zgeom1(:), zgeoh(:)
    INTEGER(KIND=JPIM), ALLOCATABLE :: itvl(:), itvh(:)

    CALL TO_FORTRAN_SPECIES(kspecies_len, cspecies, spec_name)
    NINDAT = 20200015_JPIM + INT(kmonth, KIND=JPIM) * 100_JPIM

    CALL INIT_DEFAULT_AER_STATE(ydmodel%YRML_PHY_AER%YREAERSNK, ydmodel%YRML_PHY_RAD%YREAERATM, ydcompo)
    ydmodel%YRML_CHEM%YRCHEM%KCHEM_DRYDEP = INT(kchem_drydep, KIND=JPIM)
    ydmodel%YRML_GCONF%YGFL%NCHEM = 1_JPIM
    ydmodel%YRML_GCONF%YGFL%NAERO = 0_JPIM
    ydmodel%YRML_GCONF%YGFL%NACTAERO = 0_JPIM
    ydmodel%YRML_GCONF%YGFL%NGHG = 0_JPIM
    ALLOCATE(ydmodel%YRML_GCONF%YGFL%YCHEM(1))
    ydmodel%YRML_GCONF%YGFL%YCHEM(1)%CNAME = spec_name
    ydmodel%YRML_GCONF%YGFL%YCHEM(1)%IGRIBDV = 1_JPIM
    ydmodel%YRML_GCONF%YGFL%YCHEM(1)%RMOLMASS = REAL(xmw, KIND=JPRB) * 1000.0_JPRB

    ALLOCATE(ydmodel%YRML_CHEM%YRDRYDEP%RDIMO(1))
    ALLOCATE(ydmodel%YRML_CHEM%YRDRYDEP%RCHEN(1))
    ALLOCATE(ydmodel%YRML_CHEM%YRDRYDEP%RCHENXP(1))
    ALLOCATE(ydmodel%YRML_CHEM%YRDRYDEP%RCF0(1))
    ydmodel%YRML_CHEM%YRDRYDEP%RDIMO(1) = REAL(xdimo, KIND=JPRB)
    ydmodel%YRML_CHEM%YRDRYDEP%RCHEN(1) = REAL(xchen, KIND=JPRB)
    ydmodel%YRML_CHEM%YRDRYDEP%RCHENXP(1) = REAL(xchenxp, KIND=JPRB)
    ydmodel%YRML_CHEM%YRDRYDEP%RCF0(1) = REAL(xcf0, KIND=JPRB)

    iklon = INT(klon, KIND=JPIM)
    iktiles = INT(ktiles, KIND=JPIM)
    ALLOCATE(zfrti(iklon, iktiles), zraqti(iklon, iktiles), zhflux(iklon, iktiles))
    ALLOCATE(zdepclim(iklon, 1), zdepvel(iklon, 1))
    ALLOCATE(zglat(iklon), zcvl(iklon), zcvh(iklon), zlail(iklon), zlaih(iklon))
    ALLOCATE(itvl(iklon), itvh(iklon))
    ALLOCATE(zcrb(iklon), zcrl(iklon), zcrlu(iklon), zcrh(iklon), zcrhs(iklon))
    ALLOCATE(zts(iklon), zt2m(iklon), zd2m(iklon), zrsf(iklon), zsns(iklon), zfrso(iklon))
    ALLOCATE(zkclev(iklon), zustar(iklon), zustargust(iklon), zz0m(iklon))
    ALLOCATE(zmu0(iklon), zgeom1(iklon), zgeoh(iklon))

    zfrti = REAL(pfrti, KIND=JPRB)
    zraqti = 100.0_JPRB
    zhflux = 0.0_JPRB
    zdepclim = 0.0_JPRB
    zdepvel = 0.0_JPRB
    zglat = REAL(pglat, KIND=JPRB)
    zcvl = REAL(pcvl, KIND=JPRB)
    zcvh = REAL(pcvh, KIND=JPRB)
    zlail = REAL(plail, KIND=JPRB)
    zlaih = REAL(plaih, KIND=JPRB)
    itvl = INT(ktvl, KIND=JPIM)
    itvh = INT(ktvh, KIND=JPIM)
    zcrb = 0.0_JPRB
    zcrl = REAL(pcrl, KIND=JPRB)
    zcrlu = REAL(pcrl, KIND=JPRB)
    zcrh = REAL(pcrh, KIND=JPRB)
    zcrhs = REAL(pcrhs, KIND=JPRB)
    zts = REAL(pts, KIND=JPRB)
    zt2m = REAL(pts, KIND=JPRB)
    zd2m = REAL(pts, KIND=JPRB) - 5.0_JPRB
    zrsf = REAL(prsf, KIND=JPRB)
    zsns = 0.0_JPRB
    zfrso = REAL(pfrso, KIND=JPRB)
    zkclev = REAL(pkclev, KIND=JPRB)
    zustar = REAL(pustar, KIND=JPRB)
    zustargust = REAL(pustar, KIND=JPRB)
    zz0m = 0.05_JPRB
    zmu0 = REAL(pmu0, KIND=JPRB)
    zgeom1 = 100.0_JPRB
    zgeoh = 0.0_JPRB

    IF (kscheme == 1_C_INT) THEN
      CALL DEPVEL_WSL(ydmodel, 1_JPIM, iklon, iklon, 1_JPIM, 1_JPIM, 0_JPIM, iktiles, &
        & zfrti, zglat, zcvl, zcvh, zlail, zlaih, itvl, itvh, &
        & zcrb, zcrl, zcrlu, zcrh, zcrhs, &
        & zts, zt2m, zd2m, zrsf, zsns, zfrso, zraqti, zkclev, &
        & zustar, zustargust, zz0m, zdepclim, zdepvel)
    ELSE IF (kscheme == 2_C_INT) THEN
      CALL DEPVEL_GC(ydmodel, 1_JPIM, iklon, iklon, 1_JPIM, 1_JPIM, iktiles, &
        & zfrti, zglat, zsns, zcvl, zcvh, zlail, zlaih, itvl, itvh, &
        & zcrb, zcrl, zcrlu, zcrh, zcrhs, &
        & zmu0, zrsf, zgeom1, zgeoh, zhflux, &
        & zts, zt2m, zd2m, zfrso, zraqti, zkclev, &
        & zustar, zustargust, zz0m, zdepclim, zdepvel)
    ELSE
      CALL ABOR1("cy50r1_depvel_c: invalid kscheme")
    END IF

    pdepvel = REAL(zdepvel(:, 1), KIND=C_DOUBLE)
  END SUBROUTINE cy50r1_depvel_c

END MODULE CY50R1_AERDEP_WRAPPERS
