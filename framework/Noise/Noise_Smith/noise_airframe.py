"""
MDOAirB

Description:
    - Ruído da célula: asa, empenagens, slat, flap e trem de pouso

Reference:
    - Fink, FAA-RD-77-29 (1977), na forma do manual do ANOPP, NASA TM-83199 parte 2, seção 8.8

| Authors: Alejandro Rios
| Email: aarc.88@gmail.com
| Creation: January 2021
| Language  : Python 3.8 or >
| Aeronautical Institute of Technology - Airbus Brazil

"""
import numpy as np

from framework.Noise.Noise_Smith.noise_engine import FREQUENCIES, REFERENCE_PRESSURE, ambient


def airframe_geometry(vehicle):
    """
    Geometria do avião que está sendo avaliado.
    B-30: vinha de valores fixos do avião de referência (flap de 21,1 m2 e 22,28 m,
    comprimento do trem).
    """
    wing = vehicle['wing']
    flap_chord_fraction = 1 - (wing['rear_spar_ref'] + 0.02)     # como em drag_coefficient_flap
    gears = []
    for name, count in (('main_landing_gear', 2), ('nose_landing_gear', 1)):
        gear = vehicle[name]
        gears.append(dict(count=count, wheels=int(gear['unit_wheels_number']),
                          diameter=gear['tyre_diameter'], strut=gear['piston_length']))
    return dict(
        wing=(wing['area'], wing['span']),
        horizontal_tail=(vehicle['horizontal_tail']['area'], vehicle['horizontal_tail']['span']),
        vertical_tail=(vehicle['vertical_tail']['area'], vehicle['vertical_tail']['span']),
        flap_area=flap_chord_fraction*wing['flap_span']*wing['area'],
        flap_span=wing['flap_span']*wing['span'], flap_slots=wing['flap_slots_number'],
        slats=bool(vehicle['aircraft']['slat_presence']), gears=gears)


def noise_airframe(geometry, altitude, velocity, theta, phi, flap_deflection, gear_down):
    """
    Description:
        - Ruído da célula a 1 m, em campo livre e sem absorção
    Inputs:
        - geometry - airframe_geometry
        - altitude - [m]
        - velocity - true airspeed [m/s]
        - theta - ângulo entre a direção de voo e o observador [deg]; 0 = à frente
        - phi - ângulo azimutal [deg]; 0 = embaixo do avião
        - flap_deflection - [deg]
        - gear_down - trem baixado em cada ponto
    Outputs:
        - dict com o SPL de cada fonte [dB], tempo x frequência
    """
    def column(x):
        return np.asarray(x, dtype=float).reshape(-1, 1)
    _, _, rho, mu, c = (column(x) for x in zip(*[ambient(h) for h in np.ravel(altitude)]))
    velocity = np.maximum(column(velocity), 1.0)
    theta, phi = np.radians(column(theta)), np.radians(column(phi))
    mach = velocity/c
    shift = 1 - mach*np.cos(theta)
    f = FREQUENCIES

    def level(power, directivity, spectrum):
        p2 = power*directivity*spectrum/(4*np.pi*shift**4)
        return 10*np.log10(np.maximum(p2, 1e-30)) + 20*np.log10(rho*c**2/REFERENCE_PRESSURE)

    def boundary_layer(surface):
        area, span = surface
        return 0.37*area/span*(rho*velocity*area/(mu*span))**-0.2

    def trailing_edge(S):
        # B-73: o expoente da asa era 5
        return 0.613*(10*S)**4*((10*S)**1.5 + 0.5)**-4

    # B-73: phi era o ângulo de elevação (90 graus embaixo do avião), o que
    # anulava asa, slat e flap justamente na passagem sobre o microfone
    lift_dipole = 4*np.cos(phi)**2*np.cos(theta/2)**2
    sources = {}
    for name, directivity in (('wing', lift_dipole), ('horizontal_tail', lift_dipole),
                              ('vertical_tail', 4*np.sin(phi)**2*np.cos(theta/2)**2)):
        delta = boundary_layer(geometry[name])
        sources[name] = level(4.464e-5*mach**5*delta*geometry[name][1], directivity,
                              trailing_edge(f*delta/velocity*shift))
    if geometry['slats']:
        delta = boundary_layer(geometry['wing'])
        S = f*delta/velocity*shift
        sources['slat'] = level(4.464e-5*mach**5*delta*geometry['wing'][1], lift_dipole,
                                trailing_edge(S) + trailing_edge(0.219*S))
    if flap_deflection > 0:
        angle = np.radians(flap_deflection)
        S = f*geometry['flap_area']/(geometry['flap_span']*velocity)*shift
        if geometry['flap_slots'] <= 2:
            K, spectrum = 2.787e-4, np.where(S < 2, 0.0480*S, np.where(S <= 20, 0.1406*S**-0.55, 216.49*S**-3))
        else:
            K, spectrum = 3.509e-4, np.where(S < 2, 0.0257*S, np.where(S <= 75, 0.0536*S**-0.0625, 17078*S**-3))
        directivity = 3*(np.sin(angle)*np.cos(theta) + np.cos(angle)*np.sin(theta)*np.cos(phi))**2
        sources['flap'] = level(K*mach**6*geometry['flap_area']*np.sin(angle)**2, directivity, spectrum)

    gear_energy = 0
    for gear in geometry['gears']:
        S = f*gear['diameter']/velocity*shift
        if gear['wheels'] <= 2:
            K, wheel, strut = 4.349e-4, 13.59*S**2*(12.5 + S**2)**-2.25, 5.325*S**2/(30 + S**8)
        else:
            K, wheel, strut = 3.414e-4, 0.0577*S**2*(1 + 0.25*S**2)**-1.5, 1.280*S**3*(1.06 + S**2)**-3
        wheels = level(K*mach**6*gear['wheels']*gear['diameter']**2, 1.5*np.sin(theta)**2, wheel)
        struts = level(2.753e-4*mach**6*gear['diameter']*gear['strut'],
                       3*np.sin(theta)**2*np.sin(phi)**2, strut)
        gear_energy = gear_energy + gear['count']*(10**(0.1*wheels) + 10**(0.1*struts))
    sources['landing_gear'] = np.where(column(gear_down) > 0, 10*np.log10(gear_energy), -300.0)
    return sources
