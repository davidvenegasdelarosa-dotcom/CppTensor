/*Esta libreria implementa desde 0 la clase de Tensor junto con todos sus metodos, tanto para la cpu como para la gpu. Este manejara todos los datos y pesos que utilicemos en las distintasi
 * redes neuronales que implementemos*/
#include <cstddef>
#include <stdexcept>
#include "Array.hpp"
#include "Dimension.hpp"

template <typename T>
struct TensorGPU;

template <typename T = float>
class Tensor: private Dimension{
	private: 
		Array<T> dato; //Sera el array unidimensional en el que tendremos todos los datos, organizados en dimensiones accesibles de forma logica mediante indices
		//Array<size_t> dimension; //Este nos indica el numero de elementos de cada dimension: dimension[0] = 3 indica que tenemos 3 elementos por fila
		
		size_t posicion(const Array<size_t>&) const; //Funcion para calcular la posicion del tensor a la que queremos acceder

	public: 
		//Constructor: obligamos a que tengan que indicar el numero de dimensiones y demas, mas no su inicializacion
		explicit Tensor(const Array<size_t>&);

		//En este constructor si exigimos la inicializacion
		Tensor(const Array<size_t>&, T);

		//Resto de metodos
		
		using Dimension::getNumDimensiones;
		using Dimension::getDimension;
		using Dimension::calcularTotal;
		using Dimension::operator==;

		size_t getNumEltos() const; //Devuelve el numero de elementos que tiene el tensor
		
		void fill(T); //Rellena el tensor ya inicializado

		const T& operator()(const Array<size_t>&) const; //Acceso no modificable

		T& operator()(const Array<size_t>&); //Acceso modificable
		
		Tensor<T>& operator=(const Tensor<T>&);

		Tensor<T>& operator=(const TensorGPU<T>&);

		Array<T>& getDatos();
		const Array<T>& getDato() const;
};



//Implementacion de metodos privados
template <typename T>
size_t Tensor<T>::posicion(const Array<T>& A) const{
	//Debemos controlar que no estemos intentando acceder a un elemento fuera del tensor
	if(A.getSize() != this->getNumDimensiones()) throw std::out_of_range("Tamaño invalido");

	//Ahora si, calculamos
	size_t posicion = 0;
	for(int i = 0; i < A.getSize(); i++){
		if(A[i] >= this->getDimension(i)) throw std::out_of_range("Indice invalido");
		posicion = posicion * this->getDimension(i) + A[i]; //Como "dato" es un array unidimensional, debemos acceder a las distintas dimensiones mediante logica de indices
	}
	return posicion;
}

//Implementacion de los constructores
template <typename T>
Tensor<T>::Tensor(const Array<size_t> &A): Dimension(A), dato(Dimension::calcularTotal()){}

template <typename T>
Tensor<T>::Tensor(const Array<size_t> &A, T valor): Dimension(A), dato(Dimension::calcularTotal(), valor){}

template <typename T>
size_t Tensor<T>::getNumEltos() const{
	return this->dato.getSize();
}

template <typename T>
void Tensor<T>::fill(T valor){
	for(size_t i = 0; i < this->dato.getSize(); i++) this->dato[i] = valor;
}

template <typename T>
T& Tensor<T>::operator()(const Array<size_t>& A){
	return this->dato[posicion(A)];
}

template <typename T>
const T& Tensor<T>::operator()(const Array<size_t>& A) const{
	return this->dato[posicion(A)];
}

template <typename T>
Tensor<T>& Tensor<T>::operator=(const Tensor<T>& A){
	if(!(this& == A)) throw std::out_of_range("Tamaño invalido");
	this->dato = A.getDato();
	return *this;
}

template <typename T>
Array<T>& Tensor<T>::getDatos(){
	return this->dato;
}

template <typename T>
const Array<T>& Tensor<T>::getDatos() const{
	return this->dato;
}
