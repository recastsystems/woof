! Julian day number <-> Gregorian date, written fresh from Fliegel and Van Flandern (1968),
! "A machine algorithm for processing calendar dates", Comm. ACM 11(10), 657.
! Provides the two calendar entry points radiation_astronomy.F90 calls (names and argument
! order as its call sites use them). Reference harness only.
integer function iw3jdn(iyear, month, iday)
  implicit none
  integer, intent(in) :: iyear, month, iday
  iw3jdn = iday - 32075 + 1461*(iyear + 4800 + (month - 14)/12)/4 &
       + 367*(month - 2 - (month - 14)/12*12)/12 &
       - 3*((iyear + 4900 + (month - 14)/12)/100)/4
end function iw3jdn

subroutine w3fs26(jldayn, iyear, month, iday, idaywk, idayyr)
  implicit none
  integer, intent(in) :: jldayn
  integer, intent(out) :: iyear, month, iday, idaywk, idayyr
  integer :: l, n, i, j, iw3jdn
  l = jldayn + 68569
  n = 4*l/146097
  l = l - (146097*n + 3)/4
  i = 4000*(l + 1)/1461001
  l = l - 1461*i/4 + 31
  j = 80*l/2447
  iday = l - 2447*j/80
  l = j/11
  month = j + 2 - 12*l
  iyear = 100*(n - 49) + i + l
  idaywk = mod(jldayn + 1, 7) + 1          ! 1 = Sunday
  idayyr = jldayn - iw3jdn(iyear, 1, 1) + 1
end subroutine w3fs26
