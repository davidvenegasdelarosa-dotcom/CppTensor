/*Esta libreria implementa, partiendo de la libreria de array para gpu ya implementada, un tensor para la gpu (un array de n dimensiones)*/
#pragma once
#include <cstddef>
#include "ArrayGPU.cuh"
#include "TensorBase.hpp"
#include "Tensor.hpp"

template <typename T>
struct TensorGPU: public TensorBase{
	private:
		ArrayGPU<T> dato; //El array que se almacena en la vram, asi que usamos el tad ArrayGPU
		//Array<size_t> dimension; Recordemos que tenemos este atributo, heredado de Dimension
		ArrayGPU<size_t> pDimension;
		
	public:
		//Constructores y destructor

		TensorGPU(const Array<size_t>&); //Le indicamos las dimensiones que usaremos

		TensorGPU(const Array<size_t>&, T); //Le indicamos ademas un valor para inicializar

		TensorGPU(TensorGPU<T>&&) noexcept = default;

		TensorGPU(const TensorGPU<T>&) = default;
		
		//Resto de metodos
		
		void fill(T); //Rellena el tensor ya inicializado
		
		TensorGPU<T>& operator=(const TensorGPU<T>&);

		TensorGPU<T>& operator=(const Tensor<T>&);

		TensorGPU<T>& operator=(TensorGPU<T>&&) noexcept = default;

		ArrayGPU<T>& getDato();

		ArrayGPU<size_t>& getPDimension();

		const ArrayGPU<size_t>& getPDimension() const;

		const ArrayGPU<T>& getDato() const;
	
};

//Implementacion de metodos privados

//Constructores y destructor

template <typename T>
TensorGPU<T>::TensorGPU(const Array<size_t>& A): TensorBase(A), dato(TensorBase::calcularTotal()), pDimension(A){}

template <typename T>
TensorGPU<T>::TensorGPU(const Array<size_t>& A, T valor): TensorBase(A), dato(TensorBase::calcularTotal(), valor), pDimension(A){}

//Implementacion del resto de metodos

template <typename T>
void TensorGPU<T>::fill(T valor){
	this->dato.fill(valor);
}

template <typename T>
TensorGPU<T>& TensorGPU<T>::operator=(const TensorGPU<T>& A){
	if(!(*this == A)) throw std::out_of_range("Tamaño invalido");
	this->dato = A.getDato();
	return *this;
}

template <typename T>
TensorGPU<T>& TensorGPU<T>::operator=(const Tensor<T>& A){
	if(!(*this == A)) throw std::out_of_range("Tamaño invalido");
	this->dato = A.getDato();
	return *this;
}

template <typename T>
ArrayGPU<T>& TensorGPU<T>::getDato(){
	return this->dato;
}

template <typename T>
const ArrayGPU<T>& TensorGPU<T>::getDato() const{
	return this->dato;
}

template <typename T>
ArrayGPU<size_t>& TensorGPU<T>::getPDimension(){
	return this->pDimension;
}

template <typename T>
const ArrayGPU<size_t>& TensorGPU<T>::getPDimension() const{
	return this->pDimension;
}

//Metodo de la libreria Tensor
template <typename T>
inline Tensor<T>& Tensor<T>::operator=(const TensorGPU<T>& A){
	if(!(*this == A)) throw std::out_of_range("Tamaño invalido");
	this->dato = A.getDato();
	return *this;
}

//Kernel para calcular la posicion a la que debemos acceder del array unidimensional para obtener del tensor el valor (inventado) Tensor[4][1][6][2]. Recibimos un array con los valores (4, 1, 6, 2)
__device__ size_t posicion(const size_t* puntero, const size_t* dimensiones, size_t tam){
	size_t indice = 0;
	for(size_t i = 0; i < tam; i++) indice = indice * dimensiones[i] + puntero[i]; //Suponemos, con total confianza, que ambos arrays tienen el mismo tamaño
	return indice;
}
