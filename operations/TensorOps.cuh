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

//Calcula ∑A[i] por bloques
template <typename T>
__global__ void sumatorioCUDA(const T* A, T* parcial, size_t inf, size_t sup){
	size_t indice = blockIdx.x * blockDim.x + threadIdx.x + inf; //Indice para acceder a los elementos de A
	size_t hilo = threadIdx.x;
	__shared__ T cache[HILOS]; //Guardaremos en este array el sumatorio parcial de cada bloque, el resultado final estara en cache[0]
	
	//Inicializamos cache
	cache[hilo] = (indice < sup) ? A[indice] : T{};

	__syncthreads(); //Barrera para impedir continuar sin haber terminado, todos los hilos del bloque, la seccion anterior
	
	for(size_t i = blockDim.x/2; i > 0; i>>=1){
		if(hilo < i) cache[hilo] += cache[hilo + i];
		__syncthreads();
	}
	//Guardamos el resultado de este bloque
	if(hilo == 0) parcial[blockIdx.x] = cache[hilo];
}

//Auxiliar al anterior para completar el sumatorio
template <typename T>
__global__ void sumatorioFINAL(T* resul, size_t tam){
	size_t hilo = threadIdx.x;
	T suma = T{};
	__shared__ T cache[HILOS];
	for(size_t i = hilo; i < tam; i += blockDim.x) suma += resul[i]; //Se usara en caso de que 1024 <= tam

	cache[hilo] = suma;
	
	__syncthreads();

	for(size_t i = blockDim.x/2; i > 0; i>>=1){
		if(hilo < i) cache[hilo] += cache[hilo + i];
		__syncthreads();
	}
	//Finalmente, el resultado final del sumatorio estara en resul[0]
	if(hilo == 0) resul[0] = cache[0];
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
			ArrayGPU<T> resul(bloques);
			sumatorioCUDA<<<bloques, HILOS>>>(A.getDato().getArray(), resul.getArray(), inf, sup);
			comprobarError();
			sumatorioFINAL<<<1, HILOS>>>(resul.getArray(), bloques);
			comprobarError();
			//Recuperamos el valor
			cudaError_t error = cudaMemcpy(&sum, resul.getArray(), sizeof(T), cudaMemcpyDeviceToHost);
			if(error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
		}
	}
	return sum;
}

//Funcion auxiliar para calcular el numero de bloques a lanzar
inline size_t calcularBloques(size_t c){
	return (c/HILOS) + (c % HILOS != 0);
}
