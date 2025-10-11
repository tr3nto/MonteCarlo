#include <iostream>
#include "MonteCarloGPU.h"

void AnyKey() {
    std::cout << "\nPress any key to exit...";
    std::cin.get();
}

int main()
{
    std::cout << "GPU-Accelerated Monte Carlo Stock Price Simulator\n";
    std::cout << "=================================================\n\n";

    std::cout << "Would you like to run the Monte Carlo simulation? (y/n): ";

    char choice;
    std::cin >> choice;
    std::cin.ignore(); // Clear the input buffer

    if (choice == 'y' || choice == 'Y') {
        MonteCarloGPU simulator;
        simulator.run();
    } else {
        std::cout << "Exiting program. Goodbye!\n";
    }

    AnyKey();
    return 0;
}