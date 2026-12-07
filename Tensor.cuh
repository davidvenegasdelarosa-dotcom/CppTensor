/*Esta libreria implementa desde 0 la clase de Tensor junto con todos sus metodos, tanto para la cpu como para la gpu. Este manejara todos los datos y pesos que utilicemos en las distintasi
 * redes neuronales que implementemos*/
#include <cstddef>
#include <stdexcept>
#include "Array.hpp"


template <typename T = float>
class Tensor{
	private: 
		Array<T> dato; //Sera el array unidimensional en el que tendremos todos los datos, organizados en dimensiones accesibles de forma logica mediante indices
		Array<size_t> dimension; //Este nos indica el numero de elementos de cada dimension: dimension[0] = 3 indica que tenemos 3 elementos por fila
		
		size_t posicion(const Array<size_t>&) const; //Funcion para calcular la posicion del tensor a la que queremos acceder

		static size_t calcularTotal(const Array<size_t>&); //Funcion para calcular el numero total de elementos que tendra el tensor
	public: 
		//Constructor: obligamos a que tengan que indicar el numero de dimensiones y demas, mas no su inicializacion
		explicit Tensor(const Array<size_t>&);

		//En este constructor si exigimos la inicializacion
		Tensor(const Array<size_t>&, T);

		//Resto de metodos
		size_t getNumDimensiones() const; //Devuelve el numero de dimensiones del tensor

		size_t getDimension(size_t) const; //Devuelve el tamaño de un eje dado
		
		size_t getNumEltos() const; //Devuelve el numero de elementos que tiene el tensor
		
		void fill(T); //Rellena el tensor ya inicializado

		const T& operator()(const Array<size_t>&) const; //Acceso no modificable

		T& operator()(const Array<size_t>&); //Acceso modificable
};



//Implementacion de metodos privados
template <typename T>
size_t Array<T>::posicion(const Array<T>& A){
	//Debemos controlar que no estemos intentando acceder a un elemento fuera del tensor
	if(A.getSize() > this->getNumDimensiones() || A.getSize() == 0) throw std::out_of_range("Indice invalido");

	//Ahora si, calculamos
	size_t posicion = 0;
	for(int i = 0; i < A.getSize(); i++){
		if(A[i] >= this->dimension[i]) throw std::out_of_range("Indice invalido");
		posicion = posicion * this->dimension[i] + A[i]; //Como "dato" es un array unidimensional, debemos acceder a las distintas dimensiones mediante logica de indices
	}
}

template <typename T>
size_t Tensor<T>::calcularTotal(const Array<size_t>& A){
	size_t total = 1;
	for(size_t i = 0; i < A.getSize(); i++) total *= A[i]; //Se multiplica por cada dimension adicional
	return total;
}

//Implementacion de los constructores
template <typename T>
Tensor<T>::Tensor(const Array<size_t> &A): dato(calcularTotal(A)), dimension(A){}

template <typename T>
Tensor<T>::Tensor(const Array<size_t> &A, T valor): dato(calcularTotal(A), valor), dimension(A){}

template <typename T>
size_t Tensor<T>::getNumDimensiones() const{
	return this->dimension.getSize();
}

template <typename T>
size_t Tensor<T>::getDimension(size_t i) const{
	if(i >= this->dimension.getSize()) throw std::out_of_range("Indice invalido");
	return this->dimension[i];
}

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

