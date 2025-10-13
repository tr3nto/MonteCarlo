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

void displayMenu() {
    std::cout << "\n";
    std::cout << "==========================================\n";
    std::cout << "           MAIN MENU\n";
    std::cout << "==========================================\n";
    std::cout << "1. Run Monte Carlo Simulation\n";
    std::cout << "2. Exit Program\n";
    std::cout << "==========================================\n";
    std::cout << "Enter your choice (1-2): ";
}

int main()
{
    displayLogo();

    MonteCarloGPU simulator;
    bool running = true;

    while (running) {
        displayMenu();

        std::string choice;
        std::getline(std::cin, choice);

        if (choice == "1") {
            simulator.run();
            std::cout << "\nSimulation complete!\n";
        }
        else if (choice == "2") {
            std::cout << "\nExiting program. Goodbye!\n";
            running = false;
        }
        else {
            std::cout << "\nInvalid choice. Please enter 1 or 2.\n";
        }
    }

    AnyKey();
    return 0;
}