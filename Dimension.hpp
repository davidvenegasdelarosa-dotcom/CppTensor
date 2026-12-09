//Clase Dimension: se encargara de las dimensiones que tendran los tensores, independientemente de la region en la que se almacenen (ram/vram)
#include <cstddef>
#include "Array.hpp"

class Dimension{
	private:
		Array<size_t> dimension;
	public:
		//Constructores
		Dimension(const Array<size_t>&);

		//Metodos
		size_t getNumDimensiones() const;

		size_t getDimension(size_t) const; 

		size_t calcularTotal() const; //Calcula el numero maximo de elementos
		
		bool operator==(const Dimension&) const; //Devuelve true si las dimensiones son equivalentes

};

//Constructor: obligamos a que sea un constructor por copia
Dimension::Dimension(const Array<size_t>& A): dimension(A){}

size_t Dimension::getNumDimensiones() const{
	return dimension.getSize();
}

size_t Dimension::getDimension(size_t i) const{
	return dimension[i]; //El error ya esta controlado en el tad Array
}

size_t Dimension::calcularTotal() const{
	size_t total = 1;
	for(size_t i = 0; i < dimension.getSize(); i++) total *= dimension[i];
	return total;
}

bool Dimension::operator==(const Dimension& D) const{
	bool iguales = true;
	if (this->getNumDimensiones()!=D.getNumDimensiones()) iguales = false;
	for(size_t i = 0; i < this->getNumDimensiones() && iguales; i++) iguales = (this->getDimension(i) == D.getDimension(i));
	return iguales;
}
