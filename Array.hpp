/*Esta libreria aporta la clase Array: una clase simplificada de la clase vector de la stl, la cual incorpora sus accesos e incluye su tamaño*/
#pragma once
#include <cstddef>
#include <stdexcept>
#include <random>
#include <type_traits>

template <typename T>
struct ArrayGPU;

template <typename T>
class Array{
	private:
		T * v; //El array sobre el que trabajamos
		size_t tam;
	public:
		//Constructor sin inicializar el array
		Array(size_t);

		//Constructor inicializando el array
		Array(size_t, T);

		//Constructor por copia
		Array(const Array<T>&);

		//Constructor por copia por movimiento
		Array(Array<T>&&) noexcept;

		//Destructor
		~Array();

		//Metodos para acceder a elementos y modificarlos
		T& operator[](size_t i);

		const T& operator[](size_t i) const;

		size_t getSize() const;

		//Metodo de copia
		Array<T>& operator=(const Array<T>&);

		Array<T>& operator=(const ArrayGPU<T>&);

		//Operador para copia por movimiento
		Array<T>& operator=(Array<T>&&) noexcept;

		//Devuelve el puntero del array modificable
		T* getArray(); 

		//Devuelve el puntero del array no modificable
		const T* getArray() const;

		void fill(T); //Rellena el array con un valor dado
		
		void fillRandom(T, T); //Rellena el array de valores aleatorios de un intervalo dado
};



//Implementacion de los constructores y destructor:
template <typename T>
Array<T>::Array(size_t n): v(new T[n]), tam(n){}

template <typename T>
Array<T>::Array(size_t n, T valor): v(new T[n]), tam(n){
	for(int i = 0; i < n; i++) v[i] = valor;
}

template <typename T>
Array<T>::Array(const Array<T>& A): v(new T[A.tam]), tam(A.tam){
	for(int i = 0; i < this->tam; i++) this->v[i] = A[i];
}

template <typename T>
Array<T>::Array(Array<T>&& A) noexcept: v(A.v), tam(A.tam){
	A.v = nullptr;
	A.tam = 0;
}

template <typename T>
Array<T>::~Array(){
	delete[] this->v;
}

//Implementacion del resto de metodos
template <typename T>
const T& Array<T>::operator[](size_t i) const{
	if(i >= this->tam) throw std::out_of_range("Indice invalido"); //Controlamos un posible error
	return this->v[i];
}

template <typename T>
T& Array<T>::operator[](size_t i){
	if(i >= this->tam) throw std::out_of_range("Indice invalido");
	return this->v[i];
}

template <typename T>
size_t Array<T>::getSize() const{
	return this->tam;
}

template <typename T>
Array<T>& Array<T>::operator=(const Array<T>& A){

	if(this == &A) return *this;

	T* nuevo = new T[A.tam];
	for(size_t i = 0; i < A.tam; i++) nuevo[i] = A[i];
	delete[] this->v;
	this->v = nuevo;
	this->tam = A.tam;

	return *this;
}

template <typename T>
Array<T>& Array<T>::operator=(Array<T>&& A) noexcept {
	if(this == &A) return *this;
	if(this->v != nullptr) delete[] this->v;
	this->v = A.v;
	this->tam = A.tam;
	A.v = nullptr;
	A.tam = 0;
	return *this;
}

template <typename T>
T* Array<T>::getArray(){
	return this->v;
}

template <typename T>
const T* Array<T>::getArray() const{
	return this->v;
}

template <typename T>
void Array<T>::fill(T valor){
	for(size_t i = 0; i < this->tam; i++) this->v[i] = valor;
}

template <typename T>
void Array<T>::fillRandom(T min, T max){
	//Comprobamos que el intervalo sea valido
	if(min > max) throw std::invalid_argument("Intervalo invalido");
	
	//Inicializamos el generador
	static thread_local std::mt19937 generador(
		std::random_device{}()
	);
	
	//Comprobamos el tipo de valor que tenemos, ya que no podemos tratar de igual manera a un entero que aun flotante
	if constexpr(std::is_integral_v<T>){ 
		std::uniform_int_distribution<T> distribucion(min, max);
		for(size_t i = 0; i < this->tam; i++) this->v[i] = distribucion(generador);
	}
	else if constexpr(std::is_floating_point_v<T>){
		std::uniform_real_distribution<T> distribucion(min, max);
		for(size_t i = 0; i < this->tam; i++) this->v[i] = distribucion(generador);
	}
	else static_assert(std::is_arithmetic_v<T>, "Tipo de valor incompatible con fillRandom");
}
