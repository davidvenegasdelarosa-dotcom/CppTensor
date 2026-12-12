/*Todas las operaciones algebraicas entre tensores. La nomenclatura que seguimos es la siguiente: los tensores se indican con mayusculas (A), los escalares con minusculas (c)*/
#pragma once
#include <cuda_runtime.h>
#include "../TensorGPU.cuh"
#include "../ArrayGPU.cuh"
#include <stdexcept>
#define HILOS 1024

/*En esta libreria se vera las variables inf y sup, las cuales indican el limite inferior y el limite superior, en caso de que no queramos aplicar la operacion indicada a todos los elementos del tensor.
 * Si no se indica sus valores, el limite inferior sera 0 y el limite superior sera el numero de elementos del tensor*/

//Kernels cuda
//Calcula A = A + B
template <typename T>
__global__ void addCUDA(T* A, const T* B, size_t inf, size_t sup){
	size_t i = blockIdx.x * blockDim.x + threadIdx.x + inf;
	if(i < sup) A[i] += B[i];
}

//Calcula A = A - B
template <typename T>
__global__ void subtractCUDA(T* A, const T* B, size_t inf, size_t sup){
	size_t i = blockIdx.x * blockDim.x + threadIdx.x + inf;
	if(i < sup) A[i] -= B[i];
}

//Calcula A = A + cte
template <typename T>
__global__ void addElementCUDA(T* A, T cte, size_t inf, size_t sup){
	size_t i = blockIdx.x * blockDim.x + threadIdx.x + inf;
	if(i < sup) A[i] += cte;
}

template <typename T>
__global__ void productElementCUDA(T* A, T cte, size_t inf, size_t sup){
	size_t i = blockIdx.x * blockDim.x + threadIdx.x + inf;
	if(i < sup) A[i] *= cte;
}

//Cabeceras de las funciones

template <typename T>
void add(TensorGPU<T>& A, const TensorGPU<T>& B, size_t inf = 0, size_t sup = 0);

template <typename T>
void subtract(TensorGPU<T>& A, const TensorGPU<T>& B, size_t inf = 0, size_t sup = 0);

template <typename T>
void addElement(TensorGPU<T>& A, T cte, size_t inf = 0, size_t sup = 0);

template <typename T>
void productElement(TensorGPU<T>& A, T cte, size_t inf = 0, size_t sup = 0);

inline size_t calcularBloques(size_t c);


//Funciones que llamaremos nosotros
template <typename T>
void add(TensorGPU<T>& A, const TensorGPU<T>& B, size_t inf, size_t sup){
	if(sup == 0) sup = A.getDato().getSize();
	//Comprobamos que se pueda hacer la suma
	if(!(A == B)) throw std::invalid_argument("Los dos tensores tienen dimensiones distintas");


	size_t cantidad = sup - inf;
	if(cantidad > 0){
		size_t bloques = calcularBloques(cantidad);
		addCUDA<<<bloques, HILOS>>>(A.getDato().getArray(), B.getDato().getArray(), inf, sup);
		comprobarError();
	}
}

template <typename T>
void subtract(TensorGPU<T>& A, const TensorGPU<T>& B, size_t inf, size_t sup){
	if(sup == 0) sup = A.getDato().getSize();
	if(!(A == B)) throw std::invalid_argument("Los dos tensores tienen dimensiones distintas");

	size_t cantidad = sup - inf;

	if(cantidad > 0){
		size_t bloques = calcularBloques(cantidad);
		subtractCUDA<<<bloques, HILOS>>>(A.getDato().getArray(), B.getDato().getArray(), inf, sup);
		comprobarError();
	}
}

template <typename T>
void addElement(TensorGPU<T>& A, T cte, size_t inf, size_t sup){
	if(sup == 0) sup = A.getDato().getSize();

	size_t cantidad = sup - inf;

	if(cantidad > 0){
		size_t bloques = calcularBloques(cantidad);
		addElementCUDA<<<bloques, HILOS>>>(A.getDato().getArray(), cte, inf, sup);
		comprobarError();
	}
}

template <typename T>
void productElement(TensorGPU<T>& A, T cte, size_t inf, size_t sup){
	if(sup == 0) sup = A.getDato().getSize();
	
	size_t cantidad = sup - inf;

	if(cantidad > 0){
		size_t bloques = calcularBloques(cantidad);
		productElementCUDA<<<bloques, HILOS>>>(A.getDato().getArray(), cte, inf, sup);
		comprobarError();
	}
}

inline size_t calcularBloques(size_t c){
	return c/HILOS + (c % HILOS != 0);
}
