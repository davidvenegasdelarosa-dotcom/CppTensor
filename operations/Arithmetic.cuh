/*Todas las operaciones algebraicas entre tensores. La nomenclatura que seguimos es la siguiente: los tensores se indican con mayusculas (A), los escalares con minusculas (c)*/
#pragma once
#include <cuda_runtime.h>
#include "../TensorGPU.cuh"
#include "../ArrayGPU.cuh"
#include "Operaciones.cuh"
#include "CudaTools.cuh"
#include <stdexcept>

/*En esta libreria se vera las variables inf y sup, las cuales indican el limite inferior y el limite superior, en caso de que no queramos aplicar la operacion indicada a todos los elementos del tensor.
 * Si no se indica sus valores, el limite inferior sera 0 y el limite superior sera el numero de elementos del tensor*/

//Kernels cuda
//Calcula A = A op B, donde op podra ser una suma, una resta, un producto...
template <typename T, typename Operacion>
__global__ void generalCUDA(T* A, const T* B, size_t inf, size_t sup, Operacion op){
	size_t i = blockIdx.x * blockDim.x + threadIdx.x + inf;
	if(i < sup) A[i] = op(A[i], B[i]);
}

//Calcula A = A + cte
template <typename T, typename Operacion>
__global__ void generalElementCUDA(T* A, T cte, size_t inf, size_t sup, Operacion op){
	size_t i = blockIdx.x * blockDim.x + threadIdx.x + inf;
	if(i < sup) A[i] = op(A[i], cte);
}

//Cabeceras de las funciones

template <typename T>
void suma(TensorGPU<T>& A, const TensorGPU<T>& B, size_t inf = 0, size_t sup = 0);

template <typename T>
void resta(TensorGPU<T>& A, const TensorGPU<T>& B, size_t inf = 0, size_t sup = 0);

template <typename T>
void suma(TensorGPU<T>& A, T cte, size_t inf = 0, size_t sup = 0);

template <typename T>
void resta(TensorGPU<T>& A, T cte, size_t inf = 0, size_t sup = 0);

template <typename T>
void producto(TensorGPU<T>& A, T cte, size_t inf = 0, size_t sup = 0);

template <typename T>
void division(TensorGPU<T>& A, T cte, size_t inf = 0, size_t sup = 0);


template <typename T, typename Operacion>
void general(TensorGPU<T>& A, const TensorGPU<T>& B, size_t inf, size_t sup, Operacion op){
	if(sup == 0) sup = A.getDato().getSize();
	//Comprobamos que se pueda realizar la operacion, ya que deben de tener las mismas dimensiones
	if(!(A == B)) throw std::invalid_argument("Los dos tensores tienen dimensiones distintas");
	if(inf <= sup && sup <= A.getDato().getSize()){
		size_t cantidad = sup - inf;
		size_t bloques = calcularBloques(cantidad); //Calculamos el numero de bloques que lanzamos en paralelo
		generalCUDA<<<bloques, HILOS>>>(A.getDato().getArray(), B.getDato().getArray(), inf, sup, op);
		comprobarError();
	} else throw std::invalid_argument("Intervalo invalido");
}


template <typename T, typename Operacion>
void generalElement(TensorGPU<T>& A, T cte, size_t inf, size_t sup, Operacion op){
	if(sup == 0) sup = A.getDato().getSize();
	//Comprobamos que se pueda realizar la operacion
	if(inf <= sup && sup <= A.getDato().getSize()){
		size_t cantidad = sup - inf;
		size_t bloques = calcularBloques(cantidad);
		generalElementCUDA<<<bloques, HILOS>>>(A.getDato().getArray(), cte, inf, sup, op);
		comprobarError();
	} else throw std::invalid_argument("Intervalo invalido");

}

//Funciones que llamaremos nosotros
template <typename T>
void suma(TensorGPU<T>& A, T cte, size_t inf, size_t sup){
	generalElement(A, cte, inf, sup, Sumar{});
}

template <typename T>
void suma(TensorGPU<T>& A, const TensorGPU<T>& B, size_t inf, size_t sup){
	general(A, B, inf, sup, Sumar{});
}

template <typename T>
void resta(TensorGPU<T>& A, T cte, size_t inf, size_t sup){
	generalElement(A, cte, inf, sup, Restar{});
}

template <typename T>
void resta(TensorGPU<T>& A, const TensorGPU<T>& B, size_t inf, size_t sup){
	general(A, B, inf, sup, Restar{});
}

template <typename T>
void producto(TensorGPU<T>& A, T cte, size_t inf, size_t sup){
	generalElement(A, cte, inf, sup, Producto{});
}

template <typename T>
void division(TensorGPU<T>& A, T cte, size_t inf, size_t sup){
	generalElement(A, cte, inf, sup, Division{});
}
