#include <iostream>
#include "MonteCarloGPU.h"

void AnyKey() {
    std::cout << "\nPress any key to exit...";
    std::cin.get();
}

void displayLogo() {
    std::cout << "\n";
    std::cout << "  ___  ___            _          _____           _       \n";
    std::cout << "  |  \\/  |           | |        /  __ \\         | |      \n";
    std::cout << "  | .  . | ___  _ __ | |_ ___   | /  \\/ __ _ _ __| | ___  \n";
    std::cout << "  | |\\/| |/ _ \\| '_ \\| __/ _ \\  | |    / _` | '__| |/ _ \\ \n";
    std::cout << "  | |  | | (_) | | | | ||  __/  | \\__/\\ (_| | |  | | (_) |\n";
    std::cout << "  \\_|  |_/\\___/|_| |_|\\__\\___|   \\____/\\__,_|_|  |_|\\___/ \n";
    std::cout << "\n";
    std::cout << "                     _____ _             _                  .------.\n";
    std::cout << "                    /  ___| |           | |                /  12   \\\n";
    std::cout << "                    \\ `--.| |_ ___   ___| | _____         | 11   1 |\n";
    std::cout << "                     `--. \\ __/ _ \\ / __| |/ / __|        |10  *  2|\n";
    std::cout << "                    /\\__/ / || (_) | (__|   <\\__ \\        | 9   3  |\n";
    std::cout << "                    \\____/ \\__\\___/ \\___|_|\\_\\___/         \\  8  4 /\n";
    std::cout << "                                                            `-----'\n";
    std::cout << "                                                              7 6 5\n";
    std::cout << "\n";
    std::cout << "                         GPU-Accelerated Simulation\n";
    std::cout << "              ==========================================\n";
    std::cout << "\n";
}

int main()
{
    displayLogo();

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