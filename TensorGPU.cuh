/*Esta libreria implementa, partiendo de la libreria de array para gpu ya implementada, un tensor para la gpu (un array de n dimensiones)*/
#include <cstddef>
#include "ArrayGPU.cuh"

template <typename T>
struct TensorGPU: private Dimension{
	private:
		ArrayGPU<T> dato; //El array que se almacena en la vram, asi que usamos el tad ArrayGPU
		//Array<size_t> dimension; Recordemos que tenemos este atributo, heredado de Dimension
		
	public:
		//Constructores y destructor

		TensorGPU(const Array<size_t>&); //Le indicamos las dimensiones que usaremos

		TensorGPU(const Array<size_t>&, T); //Le indicamos ademas un valor para inicializar
		
		//Resto de metodos
		
		using Dimension::getNumDimensiones;
		using Dimension::getDimension;
		using Dimension::calcularTotal;
		using Dimension::operator==;

		void fill(T); //Rellena el tensor ya inicializado
		
		TensorGPU<T>& operator=(const TensorGPU<T>&);

		TensorGPU<T>& operator=(const Tensor<T>&);

		ArrayGPU& getDato();

		const ArrayGPU& getDato() const;
	
}

//Implementacion de metodos privados

//Constructores y destructor

template <typename T>
TensorGPU<T>::TensorGPU(const Array<size_t>& A): Dimension(A), dato(Dimension::calcularTotal()){} //Aqui aprovechamos los constructores de cada clase

template <typename T>
TensorGPU<T>::TensorGPU(const Array<size_t>& A, T valor): Dimension(A), dato(Dimension::calcularTotal(), valor){}

template <typename T>
void TensorGPU<T>::fill(T valor){
	this->dato.fill(valor);
}

template <typename T>
TensorGPU<T>& TensorGPU<T>::operator=(const TensorGPU<T>& A){
	if(!(this& == A)) throw std::out_of_range("Tamaño invalido");
	this->dato = A.getDatos();
	return *this;
}

template <typename T>
TensorGPU<T>& TensorGPU<T>::operator=(const Tensor<T>& A){
	if(!(this& == A)) throw std::out_of_range("Tamaño invalido");
	this->dato = A.getDatos();
	return *this;
}

template <typename T>
ArrayGPU& TensorGPU<T>::getDato(){
	return this->dato;
}

template <typename T>
const ArrayGPU& TensorGPU<T>::getDato() const{
	return this->dato;
}

//Metodo de la libreria Tensor
template <typename T>
Tensor<T>& Tensor<T>::operator=(const TensorGPU<T>& A){
	if(!(this&==A)) throw std::out_of_range("Tamaño invalido");
	this->dato = A.getDato();
	return *this;
}
