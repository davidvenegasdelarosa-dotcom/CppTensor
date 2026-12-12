//Clase Dimension: se encargara de las dimensiones que tendran los tensores, independientemente de la region en la que se almacenen (ram/vram)
#pragma once
#include <cstddef>
#include "Array.hpp"

class TensorBase{
	private:
		Array<size_t> dimensiones;
	public:
		//Constructores
		TensorBase(const Array<size_t>&);

		//Metodos
		size_t getNumDimensiones() const;

		size_t getDimension(size_t) const; 

		size_t calcularTotal() const; //Calcula el numero maximo de elementos
		
		const Array<size_t>& getDimensiones() const;

		Array<size_t>& getDimensiones();
		
		bool operator==(const TensorBase&) const; //Devuelve true si las dimensiones son equivalentes

};

//Constructor: obligamos a que sea un constructor por copia
TensorBase::TensorBase(const Array<size_t>& A): dimensiones(A){}

size_t TensorBase::getNumDimensiones() const{
	return dimensiones.getSize();
}

size_t TensorBase::getDimension(size_t i) const{
	return dimensiones[i]; //El error ya esta controlado en el tad Array
}

size_t TensorBase::calcularTotal() const{
	size_t total = 1;
	for(size_t i = 0; i < dimensiones.getSize(); i++) total *= dimensiones[i];
	return total;
}

const Array<size_t>& TensorBase::getDimensiones() const{
	return this->dimensiones;
}

Array<size_t>& TensorBase::getDimensiones() {
	return this->dimensiones;
}

bool TensorBase::operator==(const TensorBase& D) const{
	bool iguales = true;
	if (this->getNumDimensiones()!=D.getNumDimensiones()) iguales = false;
	for(size_t i = 0; i < this->getNumDimensiones() && iguales; i++) iguales = (this->getDimension(i) == D.getDimension(i));
	return iguales;
}
