/*En esta libreria tendremos diferentes operaciones a aplicar sobre tensores; como es el caso de la media, el sumatorio... entre otros*/
#pragma once
#include <cuda_runtime.h>
#include "../TensorGPU.cuh"
#include "../ArrayGPU.cuh"
#include <stdexcept>
#define HILOS 1024

/*En esta libreria se vera las variables inf y sup, las cuales indican el limite inferior y el limite superior, en caso de que no queramos aplicar la operacion indicada a todos los elementos del tensor.
 * Si no se indica sus valores, el limite inferior sera 0 y el limite superior sera el numero de elementos del tensor*/

//Kernel cuda

//Calcula ∑A[i]
template <typename T>
__global__ void sumatorioCUDA(const T* A, T* resul, size_t inf, size_t sup){
	size_t hilo = blockIdx.x * blockDim.x + threadIdx.x + inf;
	if(hilo < sup){
		resul[hilo - inf] = A[hilo]; //Inicializamos nuestro array compartido
		hilo -= inf; //Le quitamos el incremento que usabamos para acceder a A
	}
	__syncthreads(); //Utilizamos uma barrera, asi nos aseguramos de que la siguiente fase comience sin que ningun hilo se haya quedado en la fase anterior
	if(hilo + inf < sup){
		//Aplicamos una suma en arbol
		for(size_t i = blockDim.x/2; i > 0; i>>=1){
			if(hilo < i && (hilo + i) < sup) resul[hilo] += resul[hilo+i];
			__syncthreads();
		}
		//Finalmente, el sumatorio estara en parcial[0]
	}
}

//Cabeceras de las funciones
template <typename T>
T sumatorio(const TensorGPU<T>& A, size_t inf = 0, size_t sup = 0);

inline size_t calcularBloques(size_t);

//Funciones que llamaremos nosotros
template <typename T>
T sumatorio (const TensorGPU<T>& A, size_t inf, size_t sup){
	if(sup == 0) sup = A.getDato().getSize();
	T sum = T{};
	if(inf <= sup){
		size_t cantidad = sup - inf;
		if(cantidad > 0){
			size_t bloques = calcularBloques(cantidad);
			//No podemos crear un array compartido de un tamaño que no se conoce en tiempo de compilacion, asi que usamos el arrayGPU y luego lo liberamos
			ArrayGPU<T> resul(cantidad);
			sumatorioCUDA<<<bloques, HILOS>>>(A.getDato().getArray(), resul.getArray(), sum,  inf, sup);
			comprobarError();
			//Recuperamos el valor
			cudaError_t error = cudaMemcpy(&sum, resul.getArray(), sizeof(T), cudaMemcpyDeviceToHost);
			cudaFree(resul);
			if(error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
		}
	}
	return sum;
}

//Funcion auxiliar para calcular el numero de bloques a lanzar
inline size_t calcularBloques(size_t c){
	return (c/HILOS) + (c % HILOS != 0);
}
