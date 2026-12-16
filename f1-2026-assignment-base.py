# F1-2026-assignment.py
# Numerical optimisation assignment that will simulate an F1 car and its tyre usage to help determine
# the fastest strategy to win a race. We will model tyre degradation and its effect on lap time, along
# with the reducing fuel load in a car to model how the tyres wear over time.

# imports needed to make this script work
import copy
import random
import unittest
from enum import Enum

import numpy as np
import pyswarms as ps
from deap import base, creator, tools
from matplotlib import pyplot as plt
from simanneal import Annealer

# constants for the simulation
STARTING_FUEL = 100.0 # starting fuel of all cars (Kg)
FUEL_PER_LAP = 1.5 # fuel used per lap (Kg)
BASE_LAP_TIME = 90.0 # base laptime for all cars to begin
PITSTOP_TIME = 24.0 # the amount of time it takes to complete a pit stop. includes pit entry, stop, and exit
RACE_LAPS = 52 # the total number of laps in the race. We will use silverstone as the example here

# constants that define the likelihood of two individuals having crossover
# performed and the probability that a child will be mutated. needed for the
# DEAP library
CXPB = 0.5
MUTPB = 0.2

# enumerator for the tyre compounds
class Compound(Enum):
    SOFT = 0
    MEDIUM = 1
    HARD = 2

# constants that represent the characteristics of each tyre
INITIAL_GRIP = [2.0, 1.7, 1.4]
INITIAL_DEG = [0.04, 0.03, 0.02]
SWITCH_POINT = [1.8, 1.3, 0.85]
SWITCH_DEG = [1.2, 1.2, 1.2]

class UnitTests (unittest.TestCase):
    # will check that the tyre equality function is working
    def testTyreEquality(self):
        soft_tyre_1 = Tyre(Compound.SOFT)
        soft_tyre_2 = Tyre(Compound.SOFT)
        hard_tyre = Tyre(Compound.HARD)

        # test that the comparison is working as intended
        self.assertTrue(soft_tyre_1 == soft_tyre_2)
        self.assertFalse(soft_tyre_1 == hard_tyre)

    # will check that the tyre reset function is working
    def testTyreReset(self):
        # mess with the grip and deg of a tyre. reset it and check it works
        tyre = Tyre(Compound.MEDIUM)
        tyre.grip = 1.0
        tyre.deg = 3.0
        tyre.reset()
        self.assertTrue(tyre.grip == INITIAL_GRIP[tyre.compound.value])
        self.assertTrue(tyre.deg == INITIAL_DEG[tyre.compound.value])

    # will check that the tyre grip degradation is working correctly for the soft tyre
    def testSoftTyreDegradation(self):
        # run a simulation of the soft tyre over the whole race distance and sample four values over the range to see that the tyre is degrading correctly
        tyre = Tyre(Compound.SOFT)
        values = testTyreGripDegradation(tyre, STARTING_FUEL, RACE_LAPS)
        self.assertAlmostEqual(1.9600, values[0], delta=0.0001)
        self.assertAlmostEqual(0.0000, values[18], delta=0.0001)
        self.assertAlmostEqual(1.7136, values[6], delta=0.0001)
        self.assertAlmostEqual(1.1829, values[12], delta=0.0001)

    # will check that the tyre grip degradation is working correctly for the medium tyre
    def testMediumTyreDegradation(self):
        # run a simulation of the medium tyre over the whole race distance and sample four values over the range to see that the tyre is degrading correctly
        tyre = Tyre(Compound.MEDIUM)
        values = testTyreGripDegradation(tyre, STARTING_FUEL, RACE_LAPS)
        self.assertAlmostEqual(1.6700, values[0], delta=0.0001)
        self.assertAlmostEqual(0.0000, values[27], delta=0.0001)
        self.assertAlmostEqual(1.4025, values[9], delta=0.0001)
        self.assertAlmostEqual(1.0410, values[18], delta=0.0001)

    # will check that the tyre grip degradation is working correctly for the hard tyre
    def testHardTyreDegradation(self):
        # run a simulation of the hard tyre over the whole race distance and sample four values over the range to see that the tyre is degrading correctly
        tyre = Tyre(Compound.HARD)
        values = testTyreGripDegradation(tyre, STARTING_FUEL, RACE_LAPS)
        self.assertAlmostEqual(1.3800, values[0], delta=0.0001)
        self.assertAlmostEqual(0.0000, values[42], delta=0.0001)
        self.assertAlmostEqual(1.1038, values[14], delta=0.0001)
        self.assertAlmostEqual(0.8346, values[28], delta=0.0001)

    # will check that the laptime degradation is working correctly for the soft tyre
    def testSoftLapTimeProgression(self):
        # run a simulation of the soft tyre over the whole race distance and sample four times over the range to check for correctness
        tyre = Tyre(Compound.SOFT)
        values = testTyreLapDegradation(tyre, STARTING_FUEL, RACE_LAPS)
        self.assertAlmostEqual(88.040, values[0], delta=0.001)
        self.assertAlmostEqual(91.460, values[18], delta=0.001)
        self.assertAlmostEqual(88.106, values[6], delta=0.001)
        self.assertAlmostEqual(88.457, values[12], delta=0.001)

    # will check that the laptime degradation is working correctly for the medium tyre
    def testMediumLapTimeProgression(self):
        # run a simulation of the medium tyre over the whole race distance and sample four times over the range to check for correctness
        tyre = Tyre(Compound.MEDIUM)
        values = testTyreLapDegradation(tyre, STARTING_FUEL, RACE_LAPS)
        self.assertAlmostEqual(88.330, values[0], delta=0.001)
        self.assertAlmostEqual(91.190, values[27], delta=0.001)
        self.assertAlmostEqual(88.328, values[9], delta=0.001)
        self.assertAlmostEqual(88.419, values[18], delta=0.001)

    # will check that the laptime degradation is working correctly for the hard tyre
    def testHardLapTimeProgression(self):
        # run a simulation of the hard tyre over the whole race distance and sample four times over the range to check for correctness
        tyre = Tyre(Compound.HARD)
        values = testTyreLapDegradation(tyre, STARTING_FUEL, RACE_LAPS)
        self.assertAlmostEqual(88.620, values[0], delta=0.001)
        self.assertAlmostEqual(90.740, values[42], delta=0.001)
        self.assertAlmostEqual(88.476, values[14], delta=0.001)
        self.assertAlmostEqual(88.325, values[28], delta=0.001)

    # will check to see if the strategy validation is working
    def testIsValidStrategy(self):
        # create a car with just an initial tyre and no stops. This should fail
        car = Car(1.0, 1.0, Compound.MEDIUM, [], [], RACE_LAPS)
        self.assertFalse(car.isValidStrategy())

        # have more compounds than laps and vice versa. both should fail
        car = Car(1.0, 1.0, Compound.MEDIUM, [Compound.SOFT, Compound.HARD], [22], RACE_LAPS)
        self.assertFalse(car.isValidStrategy())
        car = Car(1.0, 1.0, Compound.MEDIUM, [Compound.SOFT], [22, 44], RACE_LAPS)
        self.assertFalse(car.isValidStrategy())

        # have a strategy with one compound only. it should fail
        car = Car(1.0, 1.0, Compound.SOFT, [Compound.SOFT], [22], RACE_LAPS)
        self.assertFalse(car.isValidStrategy())

        # strategies that have a 0 lap and more than the number of laps. both should fail
        car = Car(1.0, 1.0, Compound.MEDIUM, [Compound.SOFT], [0], RACE_LAPS)
        self.assertFalse(car.isValidStrategy())
        car = Car(1.0, 1.0, Compound.MEDIUM, [Compound.SOFT], [RACE_LAPS], RACE_LAPS)
        self.assertFalse(car.isValidStrategy())

        # strategies must have the pit laps in increasing order. the first should fail the second should pass
        car = Car(1.0, 1.0, Compound.MEDIUM, [Compound.SOFT, Compound.SOFT], [44, 22], RACE_LAPS)
        self.assertFalse(car.isValidStrategy())
        car = Car(1.0, 1.0, Compound.MEDIUM, [Compound.SOFT, Compound.SOFT], [22, 44], RACE_LAPS)
        self.assertTrue(car.isValidStrategy())

    # test to see if the reset functionality of the Car works correctly
    def testResetCar(self):
        # create a car, reduce the fuel and alter the grip level of all three tyres
        car = Car(1.0, 1.0, Compound.MEDIUM, [Compound.SOFT, Compound.HARD], [22, 44], RACE_LAPS)
        car.fuel = 30.0
        car.initial_tyre.grip = 0.3
        car.pitstop_tyres[0].grip = 0.5
        car.pitstop_tyres[1].grip = 0.5

        # reset the car. the starting fuel should be back to the initial, and all three tyres should appear like new
        car.reset()
        self.assertTrue(car.fuel == STARTING_FUEL)
        self.assertTrue(car.initial_tyre == Compound.MEDIUM)
        self.assertTrue(car.pitstop_tyres[0] == Compound.SOFT)
        self.assertTrue(car.pitstop_tyres[1] == Compound.HARD)

    # test to see if the race simulation works correctly
    def testRaceSimulation(self):
        # create a car, reduce the fuel and alter the grip level of all three tyres
        car = Car(1.0, 1.0, Compound.MEDIUM, [Compound.SOFT, Compound.HARD], [22, 44], RACE_LAPS)
        car.simulateRace()

        # check that the overall race time and a sample of laps are ok
        self.assertAlmostEqual(4625.8274, car.total_race_time, delta=0.001)
        self.assertAlmostEqual(88.3000, car.laptimes[0], delta=0.001)
        self.assertAlmostEqual(88.2980, car.laptimes[9], delta=0.001)
        self.assertAlmostEqual(88.3889, car.laptimes[19], delta=0.001)
        self.assertAlmostEqual(87.3589, car.laptimes[29], delta=0.001)
        self.assertAlmostEqual(87.8923, car.laptimes[39], delta=0.001)
        self.assertAlmostEqual(87.1797, car.laptimes[51], delta=0.001)

class Tyre:
    # creates a new tyre and assumes no laps have been put on it
    # switch point determines when the tyre stops losing grip linearly and then starts to fall off the
    # cliff
    def __init__(self, compound):
        # I am using the enum values here to act as an index into the tyre characteristic lists.
        self.compound = compound
        self.grip = INITIAL_GRIP[compound.value]
        self.deg = INITIAL_DEG[compound.value]
        self.switch_point = SWITCH_POINT[compound.value]
        self.switch_deg = SWITCH_DEG[compound.value]

    # checks if two tyres are the same
    def __eq__(self, other):
        #Here tyres are same if the compound is the same.
        # following function compare a tyre against a compound directly
        if isinstance(other, Tyre):
            return self.compound == other.compound
        if isinstance(other, Compound):
            return self.compound == other
        return False

    # assumes a lap has been completed on the tyre will reduce the grip and update the deg
    # accordingly. grip and wear will also be adjusted relative to the fuel effect
    def addLap(self, fuel, grip_loss_factor):
        effect = fuel_effect(fuel)

        if self.grip > self.switch_point:
            # linear phase: lose the deg scaled by the fuel effect.
            self.grip -= self.deg * effect * grip_loss_factor
        elif self.grip > 0.2:
            # high wear phase: the deg is multiplied by the switch deg and fuel effect every lap so it compunds, then the grip is reduced by it.
            self.deg = self.deg * self.switch_deg * effect
            self.grip -= self.deg * grip_loss_factor

        # following is a situation if the tyre has fallen off the cliff
        if self.grip < 0.2: self.grip = 0.0


    # calculates the lap time of the current tyre given the current fuel load
    def calculateLapTime(self, fuel, lap_time_factor):
        lap_time = BASE_LAP_TIME * lap_time_factor

        # grip may help the car to get faster, a dead tyre adds 2 seconds.
        if self.grip > 0.2:
            lap_time -= self.grip
        else:
            lap_time += 2.0

        # 0 seconds gained at 100kgs of fuel, 2 seconds gained at 0kg
        lap_time -= 2.0 * (STARTING_FUEL - fuel) / STARTING_FUEL
        return lap_time

    # resets the tyre to its initial state
    def reset(self):
        self.grip = INITIAL_GRIP[self.compound.value]
        self.deg = INITIAL_DEG[self.compound.value]

# class that defines a car. This will also contain details of a strategy for this car as well
class Car:
    # constructor for the class, will take in a modifiers to determine how fast the car is,
    # how easy it is on its tyres, and details of a strategy (start tyre, tyres for pitstops, and pitstop laps)
    def __init__(self, lap_time_factor, grip_loss_factor, initial_tyre, pitstop_tyres, pitstop_laps, laps):
        # set the starting fuel of the car to be the default starting value
        self.fuel = STARTING_FUEL
        self.lap_time_factor = lap_time_factor
        self.grip_loss_factor = grip_loss_factor

        # the following store tyre objects rather than compounds so the wear on each set can be tracked

        self.initial_tyre = Tyre(initial_tyre)
        self.pitstop_tyres = [Tyre(compound) for compound in pitstop_tyres]
        self.pitstop_laps =  list(pitstop_laps)
        self.laps = laps
        self.total_race_time = 0.0
        self.laptimes = []

    # picks a tyre compound at random and changes it
    def changeCompound(self):
        stop = random.randrange(len(self.pitstop_tyres))
        self.pitstop_tyres[stop] = Tyre(random.choice(list(Compound)))

    # picks a pit lap at random and increments or decrements it
    def changeLap(self):
        stop = random.randrange(len(self.pitstop_laps))
        if random.random() < 0.5:
            self.pitstop_laps[stop] += 1
        else:
            self.pitstop_laps[stop] -= 1

    # energy as required by simulated annealing. this will run the race simulation and
    # return the overall race time
    def energy(self):
        self.simulateRace()
        return self.total_race_time

    # method that will determine if the current strategy is a valid strategy. The idea being is that
    # bad strategies that break the rules should be deliberatly badly marked so they are unfavouself.assertAlmostEqual(4625.8274, car.laptimes[0], delta=0.001)red
    # solutions
    def isValidStrategy(self):
        # if the car stops atleast once (assuming)
        if len(self.pitstop_laps) < 1:
            return False

        # assuming that if one tyre wears out for every stop made by the driver.
        if len(self.pitstop_laps) != len(self.pitstop_tyres):
            return False

        # atleast two diffrent compounds including the starting tyre.
        compounds = {self.initial_tyre.compound}
        for tyre in self.pitstop_tyres:
            compounds.add(tyre.compound)
        if len(compounds) < 2:
            return False

            # laps are counted from 0 in simulateRace so the first stop can't be on lap 0 and the
            # last lap of the race is laps - 1, meaning the latest a stop can be is laps - 2
        if self.pitstop_laps[0] < 1:
                return False
        if self.pitstop_laps[-1] > self.laps - 2:
                return False

        # pit laps must be strictly increasing
        for i in range(1, len(self.pitstop_laps)):
            if self.pitstop_laps[i] <= self.pitstop_laps[i - 1]:
                return False
        return True

    # defines a move as this has to be conservative we will either increment or decrement a
    # pit in lap or change a compound in a pit stop
    def move(self):
        if random.random() < 0.5:
            self.changeCompound()
        else:
            self.changeLap()

    # method that will reset the car and strategy to its starting values for another simulation
    def reset(self):
        self.fuel = STARTING_FUEL
        self.laptimes = []
        self.total_race_time = 0.0
        self.initial_tyre.reset()
        for tyre in self.pitstop_tyres:
            tyre.reset()

    # method that will simulate a race with the current car and strategy
    def simulateRace(self):
        self.reset()
        current_tyre = self.initial_tyre

        # following code penalises invalid strategies
        if not self.isValidStrategy():
            self.total_race_time = 10000.0

        #standing start
        self.total_race_time += 5.0

        for lap in range(self.laps):
            # lap time first, then wear the tyre and burn the fuel
            lap_time = current_tyre.calculateLapTime(self.fuel, self.lap_time_factor)
            current_tyre.addLap(self.fuel, self.grip_loss_factor)
            self.fuel -= FUEL_PER_LAP

            # pit at the end of this lap and fit the new tyre. the length check stops an
            # invalid strategy with fewer tyres than stops from crashing
            if lap in self.pitstop_laps:
                lap_time += PITSTOP_TIME
                stop = self.pitstop_laps.index(lap)
                if stop < len(self.pitstop_tyres):
                    current_tyre = self.pitstop_tyres[stop]

            self.laptimes.append(lap_time)
            self.total_race_time += lap_time

# wrapper class around a strategy for annealing purposes
class StrategyAnnealer(Annealer):
    # constructor for the class
    def __init__(self, state):
        super().__init__(state)

    # calls the move function of the Strategy
    def move(self):
        self.state.move()

    # calls the energy function of the Strategy
    def energy(self):
        return self.state.energy()
#Following two are global variables.
ga_car = None
pso_car = None

# container for the strategy class for doing Genetic Algorihtms
class StrategyGA(Car):
    # constructor that will take in a car and will initialise a strategy for it
    def __init__(self):
        num_stops = len(ga_car.pitstop_laps)
        start = ga_car.initial_tyre.compound

        #here, random tyres, if they dont give at least two compounds
        tyres = [random.choice(list(Compound)) for i in range(num_stops)]
        while all(tyre == start for tyre in tyres):
            tyres = [random.choice(list(Compound)) for i in range(num_stops)]

        #random distinct pit laps in order
        laps = sorted(random.sample(range(1,ga_car.laps -1), num_stops))

        super().__init__(ga_car.lap_time_factor, ga_car.grip_loss_factor, start, tyres, laps, ga_car.laps)


# function that will perform one point crossover to generate children
def crossoverStrategy(ind1, ind2):
    # copy the parents' strategies before overwriting them
    tyres1 = [tyre.compound for tyre in ind1.pitstop_tyres]
    tyres2 = [tyre.compound for tyre in ind2.pitstop_tyres]
    laps1 = list(ind1.pitstop_laps)
    laps2 = list(ind2.pitstop_laps)

    # each child takes each stop's tyre and lap from one of the parents using the roulette wheel
    for child in (ind1, ind2):
        child.pitstop_tyres = [Tyre(rouletteWheel(tyres1[i], tyres2[i])) for i in
            range(len(tyres1))]
        child.pitstop_laps = [rouletteWheel(laps1[i], laps2[i]) for i in
            range(len(laps1))]

    return ind1, ind2

# function that will evaluate a strategy
def evaluateStrategy(individual):
    individual.simulateRace()
    return (individual.total_race_time,)

# models the effect fuel will have depending on how much fuel is left in the tank. what this should do is produce a value in the range [0.88, 1.0] as removing fuel should not entirely remove tyre wear
def fuel_effect(current_fuel):
    return current_fuel / (8.3333 * STARTING_FUEL) + 0.88

# function that will generate the initial strategy for particle swarm optimisation
# the car is needed to set the initial tyre and the number of stops needed
def generateInitialStrategies(num_particles, car):
    num_stops = len(car.pitstop_laps)
    start = car.initial_tyre.compound
    particles = np.zeros((num_particles, 2 * num_stops))

    for p in range(num_particles):
        # random valid strategy, the same way as StrategyGA
        tyres = [random.choice(list(Compound)) for i in range(num_stops)]
        while all(tyre == start for tyre in tyres):
            tyres = [random.choice(list(Compound)) for i in range(num_stops)]
        laps = sorted(random.sample(range(1, car.laps - 1), num_stops))

        # put each value in the middle of its third (tyres) or lap segment (laps)
        for i in range(num_stops):
            particles[p, i] = (tyres[i].value + 0.5) / 3
            particles[p, num_stops + i] = (laps[i] + 0.5) / car.laps

    return particles

# function that will run genetic algorithms to try and find the best strategy for the given scenario
# NOTE: you will need to use the global keyword in your code here
def geneticAlgorithmsStrategy(car):
    global ga_car
    ga_car = car

    toolbox = base.Toolbox()
    toolbox.register('individual', initStrategyIndividual, creator.Individual)
    toolbox.register('population', tools.initRepeat, list, toolbox.individual)
    toolbox.register('evaluate', evaluateStrategy)
    toolbox.register('mate', crossoverStrategy)
    toolbox.register('mutate', mutateStrategy, indpb=0.2)
    toolbox.register('select', tools.selTournament, tournsize=3)

    # first gen
    population = toolbox.population(n=100)
    for individual in population:
        individual.fitness.values = toolbox.evaluate(individual)

    # keeps trac of the best strategy found
    best = tools.HallOfFame(1)
    best.update(population)

    for generation in range(100):
        # select and clone the next generation
        offspring = list(map(toolbox.clone, toolbox.select(population, len(population))))

        # crossover
        for child1, child2 in zip(offspring[::2], offspring[1::2]):
            if random.random() < CXPB:
                toolbox.mate(child1, child2)
                del child1.fitness.values
                del child2.fitness.values

        # mutation
        for mutant in offspring:
            if random.random() < MUTPB:
                toolbox.mutate(mutant)
                del mutant.fitness.values

        # evaluate the children that changed
        for individual in offspring:
            if not individual.fitness.valid:
                individual.fitness.values = toolbox.evaluate(individual)

        population[:] = offspring
        best.update(population)

    # run the best strategy again so its lap times are stored
    best[0].simulateRace()
    return best[0]

# function that will run the genetic algorithms to try and find the best strategy for the provided scenarios
def geneticStrategies(cars):
    # create the fitness and individual classes once
    if not hasattr(creator, 'FitnessMin'):
        creator.create('FitnessMin', base.Fitness, weights=(-1.0,))
    if not hasattr(creator, 'Individual'):
        creator.create('Individual', StrategyGA, fitness=creator.FitnessMin)

    return [geneticAlgorithmsStrategy(car) for car in cars]

    # function that will initialise a strategy for GA with the given start tyre
    # will also randomly generate pitstop numbers


def initStrategyIndividual(ind_class):
    return ind_class()

    # function that will mutate an individual


def mutateStrategy(individual, indpb):
    # tyres get a random compound
    for i in range(len(individual.pitstop_tyres)):
        if random.random() < indpb:
            individual.pitstop_tyres[i] = Tyre(random.choice(list(Compound)))

    # laps get incremented or decremented
    for i in range(len(individual.pitstop_laps)):
        if random.random() < indpb:
            individual.pitstop_laps[i] += random.choice([-1, 1])

    return (individual,)

# objective function for particle swarm optimisation
# NOTE: you will need to use the global keyword in your code here
def objectiveStrategy(particles):
    global pso_car
    num_stops = len(pso_car.pitstop_laps)
    costs = np.zeros(particles.shape[0])

    for p in range(particles.shape[0]):
        tyres = []
        laps = []
        for i in range(num_stops):
            # thirds for tyres, one segment per lap for laps. min() handles a value of exactly 1.0
            tyres.append(Compound(min(int(particles[p, i] * 3), 2)))
            laps.append(
                min(int(particles[p, num_stops + i] * pso_car.laps), pso_car.laps - 1)
            )

        car = Car(
            pso_car.lap_time_factor,
            pso_car.grip_loss_factor,
            pso_car.initial_tyre.compound,
            tyres,
            laps,
            pso_car.laps
        )
        car.simulateRace()
        costs[p] = car.total_race_time

    return costs

# helper function that will print out a neat degradation chart for all three tyres
def printDegChart():
    # run a sample degradation for each tyre for the whole race
    soft_tyre = Tyre(Compound.SOFT)
    medium_tyre = Tyre(Compound.MEDIUM)
    hard_tyre = Tyre(Compound.HARD)
    soft_values = testTyreGripDegradation(soft_tyre, STARTING_FUEL, RACE_LAPS)
    medium_values = testTyreGripDegradation(medium_tyre, STARTING_FUEL, RACE_LAPS)
    hard_values = testTyreGripDegradation(hard_tyre, STARTING_FUEL, RACE_LAPS)

    # print out a neat formatted chart showing the degradation process of all three tyres
    print('====', 'grip degradation', '====')
    for i in range(RACE_LAPS):
        print(i, f'{soft_values[i]:.4f}', f'{medium_values[i]:.4f}', f'{hard_values[i]:.4f}', sep='\t')

# function that will print out the information of all of our simulated runs
def printFinalStrategies(cars):
    # go through each car in turn
    print()
    for i in range(len(cars)):
        # print out the header and the race time for this strategy
        print('==== Strategy ', i, '====')
        print('Race time:', cars[i].total_race_time)

        # print out the initial starting tyre
        if cars[i].initial_tyre == Compound.SOFT:
            print('Initial Tyre: Soft')
        elif cars[i].initial_tyre == Compound.MEDIUM:
            print('Initial Tyre: Medium')
        elif cars[i].initial_tyre == Compound.HARD:
            print('Initial Tyre: Hard')

        # print out the pit stops and the tyres
        for j in range(len(cars[i].pitstop_laps)):
            print('Stop', j+1, 'Lap:', cars[i].pitstop_laps[j])
            if cars[i].pitstop_tyres[j] == Compound.SOFT:
                print('Change to Tyre: Soft')
            elif cars[i].pitstop_tyres[j] == Compound.MEDIUM:
                print('Change to Tyre: Medium')
            elif cars[i].pitstop_tyres[j] == Compound.HARD:
                print('Change to Tyre: Hard')

# helper function that will print out a neat lap chart for all three tyres
def printLapChart():
    # run a sample degradation for each tyre for the whole race
    soft_tyre = Tyre(Compound.SOFT)
    medium_tyre = Tyre(Compound.MEDIUM)
    hard_tyre = Tyre(Compound.HARD)
    soft_values = testTyreLapDegradation(soft_tyre, STARTING_FUEL, RACE_LAPS)
    medium_values = testTyreLapDegradation(medium_tyre, STARTING_FUEL, RACE_LAPS)
    hard_values = testTyreLapDegradation(hard_tyre, STARTING_FUEL, RACE_LAPS)

    # print out a neat formatted chart showing the degradation process of all three tyres
    print('====', 'laptime progression', '====')
    for i in range(RACE_LAPS):
        print(i, f'{soft_values[i]:.3f}', f'{medium_values[i]:.3f}', f'{hard_values[i]:.3f}', sep='\t')

# function that will run particle swarm optimisation in an attempt to find a solution
def PSOStrategies(cars):
        global pso_car
        results = []

        for car in cars:
            pso_car = car
            num_stops = len(car.pitstop_laps)

            # one dimension per pit tyre and one per pit lap, all between 0 and 1
            dimensions = 2 * num_stops
            bounds = (np.zeros(dimensions), np.ones(dimensions))
            options = {'c1': 1.5, 'c2': 1.5, 'w': 0.7}

            optimiser = ps.single.GlobalBestPSO(
                n_particles=50,
                dimensions=dimensions,
                options=options,
                bounds=bounds,
                init_pos=generateInitialStrategies(50, car)
            )
            best_cost, best_position = optimiser.optimize(
                objectiveStrategy,
                iters=200,
                verbose=False
            )

            # turn the best particle back into a car
            tyres = [Compound(min(int(best_position[i] * 3), 2)) for i in
                range(num_stops)]
            laps = [min(int(best_position[num_stops + i] * car.laps), car.laps - 1) for
                i in range(num_stops)]
            best_car = Car(
                car.lap_time_factor,
                car.grip_loss_factor,
                car.initial_tyre.compound,
                tyres,
                laps,
                car.laps
            )
            best_car.simulateRace()
            results.append(best_car)

        return results


# function that performs a roulette wheel randomisation on the two given values and returns the chosen on
def rouletteWheel(a, b):
    if random.random() < 0.5:
        return a
    return b

# sets up a simulated annealing run with a given initial Strategy
def simAnnealStrategy(cars):
    results = []

    for car in cars:
        # copy so the starting car isn't changed
        annealer = StrategyAnnealer(copy.deepcopy(car))
        annealer.Tmax = 50.0
        annealer.Tmin = 0.05
        annealer.steps = 20000
        annealer.updates = 0

        best_state, best_energy = annealer.anneal()
        best_state.simulateRace()
        results.append(best_state)

    return results

# simulates the grip loss of a tyre for the set number of laps, fuel load. will
# return a list of grip values for that tyre
def testTyreGripDegradation(tyre, starting_fuel, laps):
    # the list of grip values to return and the current fuel
    grip_values = []
    current_fuel = starting_fuel

    # simulate the grip loss for every lap of the tyre and add the grip to the
    # list of values
    for i in range(laps):
        tyre.addLap(current_fuel, 1.0);
        current_fuel -= FUEL_PER_LAP
        grip_values.append(tyre.grip)

    # return the list
    return grip_values

# simulates the lap time of a tyre for a set number of laps, and fuel load, will
# return a list of laptimes for the tyre
def testTyreLapDegradation(tyre, starting_fuel, laps):
    # the list of grip values to return and the current fuel
    time_values = []
    current_fuel = starting_fuel

    # simulate the grip loss for every lap of the tyre and add the grip to the
    # list of values
    for i in range(laps):
        tyre.addLap(current_fuel, 1.0);
        time_values.append(tyre.calculateLapTime(current_fuel, 1.0))
        current_fuel -= FUEL_PER_LAP

    # return the list
    return time_values

# the below code should only run it this script has been called directly
if __name__ == '__main__':
    printDegChart()
    printLapChart()
    unittest.main(exit=False) #    # exit=False so the optimisers below still run after the tests

    # define three cars that will do a one stop starting with each compound
    test_car_1 = Car(1.0, 1.0, Compound.SOFT, [Compound.MEDIUM], [20], RACE_LAPS)
    test_car_2 = Car(1.0, 1.0, Compound.MEDIUM, [Compound.SOFT], [20], RACE_LAPS)
    test_car_3 = Car(1.0, 1.0, Compound.HARD, [Compound.SOFT], [20], RACE_LAPS)

    # define two  cars that will do a two stop strategy
    test_car_4 = Car(1.0, 1.0, Compound.SOFT, [Compound.MEDIUM, Compound.SOFT], [20, 40], RACE_LAPS)
    test_car_5 = Car(1.0, 1.0, Compound.MEDIUM, [Compound.SOFT, Compound.SOFT], [20, 40], RACE_LAPS)
    test_car_6 = Car(1.0, 1.0, Compound.HARD, [Compound.SOFT, Compound.SOFT], [20, 40], RACE_LAPS)

    # run all three optimisation methods on all six cars
    simanneal_results = simAnnealStrategy([test_car_1, test_car_2, test_car_3, test_car_4, test_car_5, test_car_6])
    genetic_results = geneticStrategies([test_car_1, test_car_2, test_car_3, test_car_4, test_car_5, test_car_6])
    pso_results = PSOStrategies([test_car_1, test_car_2, test_car_3, test_car_4, test_car_5, test_car_6])

    # print out the strategies
    print('======== Annealed Strategies ========')
    printFinalStrategies(simanneal_results)
    print('======== Evolved Strategies ========')
    printFinalStrategies(genetic_results)
    print('======== Swarm Strategies ========')
    printFinalStrategies(pso_results)
