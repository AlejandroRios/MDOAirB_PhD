"""Ruído: fontes, níveis e certificação, contra resultados publicados e soluções à mão."""
import copy
import glob
import pickle

import numpy as np
import pytest

from framework.Noise.Noise_Smith import noise_airframe as af
from framework.Noise.Noise_Smith import noise_engine as ne
from framework.Noise.Noise_Smith import noise_levels as nl
from framework.Noise.Noise_Smith import noise_receiver as nr
from framework.Noise.Noise_Smith.noise_calculation import noise_calculation
from framework.Sizing.airplane_sizing_check import chapter14_cumulative_limit


def column(**values):
    return {k: np.array([[float(v)]]) for k, v in values.items()}


def test_jet_against_the_worked_example_of_stone():
    """
    NASA TM X-71618, apêndice C: bocal coaxial com plugue a 30,5 m. O relatório
    chega a 99,7 dB a 90 graus. O código usa a forma revista (ANOPP 8.6).
    """
    ft = 0.3048
    state = column(core_velocity=1200*ft, bypass_velocity=960*ft, core_area=0.279, bypass_area=0.948,
                   core_temperature=700, bypass_temperature=322, core_density=0.561, rho=1.227, T=288.15,
                   c=1116*ft, velocity=400*ft, mach=400/1116)

    def overall(theta):
        return ne.add_levels(*ne.nozzle(state, np.array([[theta]]))[0]) - 20*np.log10(30.5)
    assert overall(90.0) == pytest.approx(99.7, abs=1.0)
    # A 150 graus a revisão fica 3,1 dB abaixo do exemplo (106,0 dB): acrescentou a
    # directividade Dm (-2,0 dB) e o fator de movimento 1/(1 - M cos) (-1,2 dB).
    revision = np.interp(150*(1200/1116)**0.1, ne.JET_SPECTRUM_ANGLE, ne.JET_DIRECTIVITY) \
        - 10*np.log10(1 - 400/1116*np.cos(np.radians(150)))
    assert overall(150.0) - revision == pytest.approx(106.0, abs=1.0)


def test_jet_tables_are_read_with_the_right_axes():
    # em cada ângulo as bandas somam 1, por construção da tabela II do ANOPP
    assert (10**(0.1*ne.JET_SPECTRUM)).sum(axis=1) == pytest.approx(1, abs=0.05)
    # deslocamento de frequência do exemplo de Stone: V2/V1 = 0,8 e log(1 + A2/A1) = 0,643 dão 0,515
    assert ne._frequency_shift([[0.8, 0.643]])[0] == pytest.approx(0.515, abs=0.01)


def test_jet_noise_falls_with_flight_speed():
    state = column(core_velocity=450, bypass_velocity=290, core_area=0.3, bypass_area=1.0, core_temperature=800,
                   bypass_temperature=330, core_density=0.5, rho=1.225, T=288.15, c=340.3, velocity=0, mach=0)
    flying = dict(state, velocity=np.array([[80.0]]), mach=np.array([[80/340.3]]))
    theta = np.array([[90.0]])
    assert 3 < (ne.nozzle(state, theta) - ne.nozzle(flying, theta)).max() < 9


def test_tone_falls_in_the_band_that_contains_it():
    for frequency, band in ((1000, 13), (3200, 18), (3700, 19), (9500, 23), (12000, None)):
        energy = ne.tone_levels(np.array([[100.0]]), np.array([[float(frequency)]]), [(1, 0.0)])[0]
        assert list(np.flatnonzero(energy)) == ([] if band is None else [band])


GEOMETRY = dict(wing=(100., 30.), horizontal_tail=(25., 10.), vertical_tail=(20., 6.), flap_area=17.,
                flap_span=22., flap_slots=2, slats=True,
                gears=[dict(count=2, wheels=2, diameter=1.0, strut=1.5)])


def test_airframe_directivity_and_speed_law():
    def levels(speed=70., phi=0.):
        return af.noise_airframe(GEOMETRY, [100.], [speed], [90.], [phi], 30, [1])
    below, beside = levels(), levels(phi=90.)
    # asa e slat são dipolos verticais; a deriva, lateral
    for source in ('wing', 'slat', 'horizontal_tail'):
        assert below[source].max() > beside[source].max() + 100
    assert beside['vertical_tail'].max() > below['vertical_tail'].max() + 100
    # V^6 no trem: +18 dB na soma ao dobrar a velocidade
    def overall(level):
        return 10*np.log10(np.sum(10**(0.1*level)))
    assert overall(levels(100.)['landing_gear']) - overall(levels(50.)['landing_gear']) == pytest.approx(18, abs=2.5)


def test_noy_reference_point_and_curve_continuity():
    # por definição, 1 noy = 40 dB em 1 kHz, e dobra a cada 10 dB
    spl = np.full((3, 24), -100.0)
    spl[:, 13] = [40, 50, 60]
    assert nl.calculate_NOY(spl)[:, 13] == pytest.approx([1, 2, 4], rel=1e-3)
    assert nl.calculate_PNL(nl.calculate_NOY(spl)) == pytest.approx([40, 50, 60], abs=0.01)
    grid = np.arange(0, 120, 0.1)
    noy = nl.calculate_NOY(np.repeat(grid[:, None], 24, axis=1))
    assert (np.diff(noy, axis=0) >= -1e-2).all()


def test_silence_gives_a_finite_level():
    assert np.isfinite(nl.calculate_EPNdB(np.arange(0, 10, 0.5), nl.calculate_PNLT(np.zeros((20, 24)))))


def test_tone_correction():
    smooth = 80 - 0.5*np.arange(24)
    assert nl.tone_correction(smooth) == pytest.approx(0, abs=1e-9)
    for band, factor in ((6, 1/6), (13, 1/3), (22, 1/6)):
        spectrum = smooth.copy()
        spectrum[band] += 12
        assert nl.tone_correction(spectrum) == pytest.approx(12*factor, abs=0.35)


def test_epnl_of_constant_level_and_time_step():
    # 10 s a 90 PNdB dão 90 EPNdB
    assert nl.calculate_EPNdB(np.array([0, 10.0]), np.array([90.0, 90.0])) == pytest.approx(90)
    pulse = lambda t: 90 - 0.2*(t - 30)**2
    fine, uneven = np.arange(0, 60, 0.25), np.sort(np.concatenate([np.arange(0, 60, 1.0), np.arange(20, 40, 0.2)]))
    assert nl.calculate_EPNdB(uneven, pulse(uneven)) == pytest.approx(nl.calculate_EPNdB(fine, pulse(fine)), abs=0.1)


def test_emission_angle_and_symmetry(monkeypatch):
    """Antes de passar pelo microfone o avião mostra a frente do motor; depois, o jato."""
    seen = {}
    monkeypatch.setattr(nr, 'noise_engine', lambda s, d, theta: seen.update(theta=theta) or {})
    path = dict(time=np.arange(3.), distance=np.array([-1000., 0., 1000.]), altitude=np.full(3, 101.2),
                gamma=np.zeros(3), speed=np.full(3, 70.), gear_down=np.zeros(3))
    nr.received_levels(path, None, None, GEOMETRY, 10, 0.0, 0.0, 70, 2)
    assert seen['theta'] == pytest.approx([np.degrees(np.arctan(0.1)), 90, 180 - np.degrees(np.arctan(0.1))])


def test_chapter14_limits():
    # Capítulo 3, bimotor: 94 + 98 + 89 até 35 t e 103 + 105 + 101 acima de 400 t
    assert chapter14_cumulative_limit(20000) == pytest.approx(94 + 98 + 89 - 17)
    assert chapter14_cumulative_limit(500000) == pytest.approx(103 + 105 + 101 - 17)
    # limites impressos nos certificados EASA: E175 a 38,79 t e A320 a 77 t
    assert chapter14_cumulative_limit(38790) == pytest.approx(94.4 + 89.0 + 98.3 - 17, abs=0.1)
    assert chapter14_cumulative_limit(77000) == pytest.approx(96.9 + 91.7 + 100.7 - 17, abs=0.1)


@pytest.fixture(scope='module')
def vehicle():
    for path in sorted(glob.glob('Database/Family/101_to_160/all_dictionaries/*.pkl')):
        with open(path, 'rb') as f:
            saved = pickle.load(f)['vehicle']
        if saved['engine']['type'] == 0:
            return saved
    pytest.skip('sem aeronave turbofan no banco')


def test_certification_noise_responds_to_the_design(vehicle):
    before = pickle.dumps(vehicle)
    base = np.array(noise_calculation(vehicle))
    assert pickle.dumps(vehicle) == before                  # não altera o avião
    assert np.isfinite(base).all() and (base > 75).all() and (base < 110).all()
    heavier = copy.deepcopy(vehicle)
    for mass in ('maximum_takeoff_weight', 'maximum_landing_weight'):
        heavier['aircraft'][mass] *= 1.1
    heavier = np.array(noise_calculation(heavier))
    assert heavier[0] > base[0] and heavier[2] > base[2]


def test_turboprop_has_no_noise_model(vehicle):
    turboprop = dict(vehicle, engine=dict(vehicle['engine'], type=1))
    assert np.isnan(noise_calculation(turboprop)).all()


def test_noise_constraint_modes(monkeypatch):
    from framework.Sizing import airplane_sizing_check as sizing
    monkeypatch.delenv('MDOAIRB_NOISE_CONSTRAINT', raising=False)
    assert not sizing.noise_constraint_active() and sizing.noise_flag(300.0, 50000) == 0
    limit4, limit14 = sizing.cumulative_noise_limit(50000, 4), sizing.cumulative_noise_limit(50000, 14)
    assert limit4 - limit14 == pytest.approx(7)
    for mode, limit in (('1', limit14), ('14', limit14), ('4', limit4)):
        monkeypatch.setenv('MDOAIRB_NOISE_CONSTRAINT', mode)
        assert sizing.noise_constraint_active()
        assert sizing.noise_flag(limit - 0.1, 50000) == 0 and sizing.noise_flag(limit + 0.1, 50000) == 1
    # turboélice: sem modelo de hélice, a restrição não é avaliada
    assert sizing.noise_flag(float('nan'), 20000, engine_type=1) == 0
    assert sizing.noise_flag(float('nan'), 20000, engine_type=0) == 1
