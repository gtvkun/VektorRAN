"""Equivalente a networkGeometry.exampleMovement (Vienna 5G SL Simulator).

Plota um exemplo de todas as funções de movimento e mostra o mecanismo de
manter o usuário na ROI (useMirroring).

NOTA: depende de ``parameters.user.PredefinedPositions`` e
``parameters.user.movement.*``, importados dentro da função (podem ainda
não estar portados).
"""
import numpy as np


def _create_plot(params):
    import matplotlib.pyplot as plt
    plt.figure()
    plt.xlabel('x')
    plt.ylabel('y')
    plt.grid(True)
    plt.xlim([params.regionOfInterest.xMin, params.regionOfInterest.xMax])
    plt.ylim([params.regionOfInterest.yMin, params.regionOfInterest.yMax])


def example_movement():
    """Plota exemplos de RandomWalk, RandomDirection, Predefined e Static."""
    import matplotlib.pyplot as plt
    from parameters.parameters import Parameters
    from parameters.user.predefined_positions import PredefinedPositions
    from parameters.user.movement.random_walk import RandomWalk
    from parameters.user.movement.random_direction import RandomDirection
    from parameters.user.movement.predefined import Predefined
    from parameters.user.movement.static import Static

    plt.close('all')

    useMirroring = False  # posições fora da ROI são refletidas de volta

    factor = 2 if useMirroring else 1

    # parâmetros
    params = Parameters()
    params.time.slotsPerChunk = 100
    params.time.numberOfChunks = 10
    params.set_dependent_parameters()
    nUsers = 5
    userParameters = PredefinedPositions()
    userParameters.positions = np.zeros((3, nUsers))
    nSlotsTotal = params.time.nSlotsTotal

    # Random Walk
    userParameters.movement = RandomWalk()
    userParameters.speed = 40000 / 3.6 * factor
    userParameters.movement.correlation = 0
    users = userParameters.generate_predefined_positions(userParameters, params, [])
    userParameters.movement.movementFunction(users, userParameters, params)
    _create_plot(params)
    plt.title('Random Walk')
    for i in range(nUsers):
        plt.scatter(users[i].positionList[0, :], users[i].positionList[1, :])

    # Random direction
    userParameters.movement = RandomDirection()
    userParameters.speed = 1000 / 3.6 * factor
    users = userParameters.generate_predefined_positions(userParameters, params, [])
    userParameters.movement.movementFunction(users, userParameters, params)
    _create_plot(params)
    plt.title('Random Direction')
    for i in range(nUsers):
        plt.scatter(users[i].positionList[0, :], users[i].positionList[1, :])

    # Predefined
    userParameters.positions = np.zeros((3, 1))
    userParameters.movement = Predefined()
    s = np.arange(1, nSlotsTotal + 1)
    userParameters.movement.positionList = np.vstack((s - 10, 1.5 * s - 10, np.zeros(nSlotsTotal))) * factor / 5
    user = userParameters.generate_predefined_positions(userParameters, params, [])
    userParameters.movement.movementFunction(user, userParameters, params)
    _create_plot(params)
    plt.title('Predefined')
    plt.scatter(user[0].positionList[0, :], user[0].positionList[1, :])

    # Static
    userParameters.positions = np.array([[300 * factor], [50], [0]])
    userParameters.movement = Static()
    user = userParameters.generate_predefined_positions(userParameters, params, [])
    userParameters.movement.movementFunction(user, userParameters, params)
    _create_plot(params)
    plt.title('Static')
    plt.scatter(user[0].positionList[0, :], user[0].positionList[1, :])

    plt.show()
