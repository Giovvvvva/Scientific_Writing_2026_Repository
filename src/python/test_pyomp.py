from numba.openmp import njit
from numba.openmp import openmp_context as openmp
from numba.openmp.omp_runtime import omp_get_wtime, omp_set_num_threads, omp_get_thread_num, omp_get_num_threads
import time

# Code to test all the PyOMP functionalities required for the project.

def test_omp_function_get_wtime():
    print("Run Test: 'test_omp_function_get_wtime' ")
    for i in range(1,10):
        print("Run: ", i)
        start = omp_get_wtime()
        time.sleep(5)
        end = omp_get_wtime()
        print("omp_get_wtime sleeps for: ", end - start)
        print("-------------------------")
        '''
        omp_get_wtime() seems to also work when not initialized with @njit
        '''
        
@njit
def test_omp_function_get_wtime_njit():
    print("Run Test: 'test_omp_function_get_wtime_njit' ")
    omp_set_num_threads(2)
    e2e_start = omp_get_wtime()
    with openmp("parallel for"):
        for i in range(0,2):
            print("Run: ", i)
            start = omp_get_wtime()
            # thorws error because time is not part of the numba included libraries
            # time.sleep(5)
            while omp_get_wtime() - start < 5.0:   # manually busy-wait 5s
                pass
            end = omp_get_wtime()
            print("Thread working: ", omp_get_thread_num(),"of", omp_get_num_threads())
            print("omp_get_wtime sleeps for: ", end - start)
            print("-------------------------")
    e2e_end = omp_get_wtime()
    print("E2E: ", e2e_end - e2e_start)

def test_omp_function_set_get_num_threads():
    print("Run Test: 'test_omp_function_set_get_num_threads' ")
    omp_set_num_threads(4)
    numb_of_threads = omp_get_num_threads()
    print("The number of threads set is: ", numb_of_threads)

@njit
def test_omp_function_set_get_num_threads_njit():
    print("Run Test: 'test_omp_function_set_get_num_threads_njit' ")
    omp_set_num_threads(4)
    with openmp("parallel"):
        numb_of_threads = omp_get_num_threads()
        print("The number of threads set is: ", numb_of_threads)
    '''
    Without parallel region it prints 1, else it prints here 4 times the numb_of_threads is 4
    Assumption: omp_set_num_threads only works if a parallel region is there
    '''

@njit
def test_omp_function_set_get_num_threads_njit_wo_parallel():
    print("Run Test: 'test_omp_function_set_get_num_threads_njit_wo_parallel' ")
    omp_set_num_threads(4)
    numb_of_threads = omp_get_num_threads()
    print("The number of threads set is: ", numb_of_threads)

@njit
def hello():
    with openmp("parallel num_threads(8)"):
        print("hello thread", omp_get_thread_num(),"of", omp_get_num_threads())
    


'''
These tests are a result of lack of documentation found about the PyOmp runtime functions used in this project: omp_get_wtime, omp_set_num_threads, omp_get_thread_num, omp_get_num_threads
'''
if __name__ == "__main__":
    '''
    wget_time seems to work inside and outside @njit decorators    
    '''
    test_omp_function_get_wtime()
    # time.sleep does not work inside njit precompiled functions!
    test_omp_function_get_wtime_njit()

    '''
    For set and get number of threads it works only for a following parallel region.
    '''
    test_omp_function_set_get_num_threads()
    test_omp_function_set_get_num_threads_njit()
    test_omp_function_set_get_num_threads_njit_wo_parallel()