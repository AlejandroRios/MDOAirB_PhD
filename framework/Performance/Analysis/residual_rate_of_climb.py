"""
MDOAirB

Description:
    - This module calculates the residual rate of climb

Reference:
    - 

TODO's:
    -

| Authors: Alejandro Rios
| Email: aarc.88@gmail.com
| Creation: January 2021
| Last modification: July 2021
| Language  : Python 3.8 or >
| Aeronautical Institute of Technology - Airbus Brazil

"""
# =============================================================================
# IMPORTS
# =============================================================================
import numpy as np

from framework.Attributes.Atmosphere.atmosphere_ISA_deviation import atmosphere_ISA_deviation
# from framework.Aerodynamics.aerodynamic_coefficients import zero_fidelity_drag_coefficient
from framework.Aerodynamics.aerodynamic_coefficients_ANN import aerodynamic_coefficients_ANN
# =============================================================================
# CLASSES
# =============================================================================

# =============================================================================
# FUNCTIONS
# =============================================================================
ft_to_m = 0.3048
kt_to_ms = 0.514444
def residual_rate_of_climb(vehicle, airport_departure, weight_takeoff, engine_cruise_thrust, altitude=None):
    """
    Description:
        - T/W de decolagem necessário para manter a razão de subida residual
          (performance['residual_rate_of_climb'], ft/min) na altitude e Mach
          de cruzeiro, com o peso de decolagem.
        - B-52: a versão anterior usava a L/D de decolagem (CLmax_TO/1,44 ao
          nível do mar) e ignorava a razão de subida exigida.
    Inputs:
        - vehicle - dictionary containing aircraft parameters
        - airport_departure - not used, kept for compatibility
        - weight_takeoff - [N]
        - engine_cruise_thrust - thrust of one engine at cruise condition [N]
        - altitude - altitude where engine_cruise_thrust was computed [ft];
          default operations['cruise_altitude']
    Outputs:
        - thrust_to_weight_residual - required takeoff thrust-to-weight ratio
    """
    aircraft = vehicle['aircraft']
    wing = vehicle['wing']
    engine = vehicle['engine']
    operations = vehicle['operations']
    performance = vehicle['performance']

    if altitude is None:
        altitude = operations['cruise_altitude']  # [ft]
    mach = operations['mach_cruise']
    _, _, _, _, _, rho, _, a = atmosphere_ISA_deviation(altitude, 0)
    V = mach*a*kt_to_ms  # [m/s]
    # Peso no início do cruzeiro: decolagem menos ~2% gastos na subida.
    weight_top_of_climb = 0.98*weight_takeoff
    CL = weight_top_of_climb/(0.5*rho*V**2*wing['area'])

    CD_wing, _ = aerodynamic_coefficients_ANN(
        vehicle, altitude*ft_to_m, mach, CL, 0, 0)
    CD_ubrige = wing['friction_coefficient'] * \
        (aircraft['wetted_area'] - wing['wetted_area'])/wing['area']
    L_to_D = CL/(CD_wing + CD_ubrige)

    rate_of_climb = performance['residual_rate_of_climb']*ft_to_m/60  # [m/s]
    thrust_to_weight_cruise = 1/L_to_D + rate_of_climb/V
    thrust_lapse = float(np.ravel(engine_cruise_thrust)[0])/float(np.ravel(engine['maximum_thrust'])[0])
    return float(thrust_to_weight_cruise/thrust_lapse)


def residual_rate_of_climb2(vehicle, airport_departure, weight_takeoff,engine_TO_thrust):
    """
    Description:
        - This function calculates the residual rate of climb
    Inputs:
        - vehicle - dictionary containing aircraft parameters
        - airport_departure
        - weight_takeoff - takeoff weight [N]
        - engine_cruise_thrust - [N]
    Outputs:
        - thrust_to_weight_residual
    """

    aircraft = vehicle['aircraft']
    wing = vehicle['wing']
    engine = vehicle['engine']
    
    V_Vmd = np.sqrt(np.sqrt(3))
    CL_CLmd = 1/(V_Vmd**2)

    M_cruise = 0.85
    f_taper = 0.005*(1 + 1.5*(wing['taper_ratio']- 0.6)**2)
    e = 1/(1 + 0.12*M_cruise**6)/(1 + (0.142 + wing['aspect_ratio']*(10*wing['mean_thickness'])**0.33*f_taper)/np.cos(wing['sweep_c_4']*np.pi/180)**2 + 0.1*(3*aircraft['number_of_engines'] + 1)/(4 + wing['aspect_ratio'])**0.8)

    # CD_takeoff = zero_fidelity_drag_coefficient(aircraft_data, CL_maximum_takeoff, phase)
    # Input for neural network: 0 for CL | 1 for alpha
    switch_neural_network = 0
    alpha_deg = 1
    CD_wing, CL_wing = aerodynamic_coefficients_ANN(
        vehicle, 30000*ft_to_m, M_cruise , 0, alpha_deg,switch_neural_network)

    CL_md = np.sqrt(CD_wing*np.pi*wing['aspect_ratio']*e)

    CL = CL_CLmd/CL_md

    k_E = 15.8

    Swet_Sw = 6.1
    Emax =  k_E *np.sqrt(wing['aspect_ratio']/Swet_Sw)
    E = Emax *2/(1/CL_CLmd+CL_CLmd)

    Tcr_Tto = weight_takeoff/(engine_TO_thrust*E)

    thrust_to_weight_residual = 1/(Tcr_Tto*E)    


    return thrust_to_weight_residual
    
# =============================================================================
# MAIN
# =============================================================================

# =============================================================================
# TEST
# =============================================================================
