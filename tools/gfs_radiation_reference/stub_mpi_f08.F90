! Serial stand-in for the MPI Fortran 2008 bindings: the reference driver runs on one rank.
module mpi_f08
  implicit none
  type, bind(C) :: MPI_Comm
     integer :: MPI_VAL = 0
  end type
  type, bind(C) :: MPI_Datatype
     integer :: MPI_VAL = 0
  end type
  type(MPI_Comm), parameter :: MPI_COMM_WORLD = MPI_Comm(0)
  type(MPI_Datatype), parameter :: MPI_INTEGER = MPI_Datatype(1), MPI_REAL = MPI_Datatype(2), &
       MPI_DOUBLE_PRECISION = MPI_Datatype(3), MPI_LOGICAL = MPI_Datatype(4), &
       MPI_CHARACTER = MPI_Datatype(5), MPI_C_BOOL = MPI_Datatype(6), MPI_REAL4 = MPI_Datatype(7), &
       MPI_REAL8 = MPI_Datatype(8)
  integer, parameter :: MPI_SUCCESS = 0
contains
  subroutine mpi_bcast(buffer, count, datatype, root, comm, ierror)
    type(*), dimension(..), intent(inout) :: buffer
    integer, intent(in) :: count, root
    type(MPI_Datatype), intent(in) :: datatype
    type(MPI_Comm), intent(in) :: comm
    integer, optional, intent(out) :: ierror
    if (present(ierror)) ierror = 0
  end subroutine
  subroutine mpi_barrier(comm, ierror)
    type(MPI_Comm), intent(in) :: comm
    integer, optional, intent(out) :: ierror
    if (present(ierror)) ierror = 0
  end subroutine
  subroutine mpi_abort(comm, errorcode, ierror)
    type(MPI_Comm), intent(in) :: comm
    integer, intent(in) :: errorcode
    integer, optional, intent(out) :: ierror
    stop 99
  end subroutine
end module mpi_f08
