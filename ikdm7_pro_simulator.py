import numpy as np
from scipy.integrate import quad
import matplotlib.pyplot as plt
from dataclasses import dataclass
from typing import Dict, List, Optional

# ==============================================================================
# 1. ФИЗИЧЕСКИЕ И КОСМОЛОГИЧЕСКИЕ КОНСТАНТЫ
# ==============================================================================
H0_GYR = 0.0688          # Постоянная Хаббла (1/млрд лет)
OMEGA_M = 0.315          # Плотность материи
OMEGA_L = 0.685          # Плотность темной энергии
I_CELL_THRESHOLD = 100.0 # Порог первой самовоспроизводящейся клетки (I_клетка)

# ==============================================================================
# 2. ПРОФИЛЬ ПЛАНЕТАРНОЙ СИСТЕМЫ (ВЕРСИЯ PRO)
# ==============================================================================
@dataclass
class PlanetProProfile:
    name: str
    age_myr: float                  # Возраст системы (млн лет)
    distance_ly: float              # Расстояние от Земли (св. лет)
    redshift_z: float = 0.0         # Красное смещение z
    
    # Уровень 1 и 2: Галактика и Звезда
    metallicity_fe_h: float = 0.0   # Металличность [Fe/H]
    uv_flux_wm2: float = 0.05       # Поток полезного УФ (Вт/м^2)
    flare_activity: float = 0.2     # Вспышечная активность звезды (0..1)
    giant_shield_idx: float = 0.8   # Роль газовых гигантов (0..1)
    orbital_resonance: float = 0.3  # Приливной резонанс орбиты (0..1)
    is_tidally_locked: bool = False # Приливной захват (одной стороной к звезде)
    
    # Уровень 3: Планета, недра и ресурсы S(t)
    core_dynamo_ut: float = 35.0    # Магнитное поле ядра (мкТл)
    core_cooling_rate: float = 0.0001
    tectonics_idx: float = 0.85     # Тектоника плит (восполнение фосфора S(t))
    initial_phosphorus: float = 1.0 # Начальный запас доступного сырья S(0) (усл. ед.)
    ocean_depth_km: float = 3.5     # Средняя глубина океана (>80 км -> риск льда-VII)
    land_fraction: float = 0.3      # Доля суши (0..1)
    has_large_moon: bool = True     # Наличие крупного спутника
    subsurface_ocean: bool = False  # Подледный океан в контакте с каменным дном
    
    # Уровень 4 и 5: Импакты, магнетизм и диффузия
    meteorite_magnetism_mt: float = 65.0 # Намагниченность метеоритов (мТл)
    pore_matrix_quality: float = 0.85    # Качество нанопористой сетки (0..1)
    diffusion_coeff: float = 0.04        # Коэффициент переноса D между зонами планеты
    autocatalysis_alpha: float = 1.15    # Показатель кооперации РНК+пептиды (alpha > 1)
    
    # Уровень 7: Атмосфера и телескопы
    crust_buffer_myr: float = 1100.0
    cloud_cover_idx: float = 0.4
    is_transiting: bool = True

# ==============================================================================
# 3. ЯДРО СИМУЛЯТОРА ИКДМ-7 PRO (3D-ЗОНЫ + РЕСУРС S(t) + ПАМЯТЬ КРАТЕРОВ)
# ==============================================================================
class IKDM7ProSimulator:
    def __init__(self, critical_exponent_n: float = 1.5):
        self.n = critical_exponent_n
        # 3 пространственные зоны планеты: [0: Экватор/День, 1: Терминатор/Умеренная, 2: Полюс/Ночь]
        self.zone_names = ["Экватор/День", "Терминатор/Лагуны", "Полюс/Ночь"]

    @staticmethod
    def fermi_dirac(x: float, x_crit: float, delta_x: float) -> float:
        z = np.clip((x - x_crit) / delta_x, -50.0, 50.0)
        return 100.0 / (1.0 + np.exp(-z))

    @staticmethod
    def cosmological_lookback_myr(z: float) -> float:
        if z <= 1e-7:
            return 0.0
        integrand = lambda zp: 1.0 / ((1.0 + zp) * np.sqrt(OMEGA_M * (1.0 + zp)**3 + OMEGA_L))
        val, _ = quad(integrand, 0.0, z)
        return (val / H0_GYR) * 1000.0

    def get_zone_modifiers(self, p: PlanetProProfile) -> np.ndarray:
        """Расчет локальной эффективности 'сетки' и циклов по 3 зонам планеты."""
        if p.subsurface_ocean and p.land_fraction == 0.0:
            # Подледный мир (Европа): активность идет на дне океана (термофорез)
            return np.array([0.55, 0.60, 0.50])
        if p.is_tidally_locked:
            # Приливной захват: день перегрет/облучен, ночь заморожена, оптимум в кольце терминатора
            return np.array([0.25, 1.25, 0.30])
        # Обычное вращение (Земля): максимум в умеренных широтах и прибрежных лагунах
        return np.array([0.85, 1.15, 0.45])

    def evaluate_macro_physics(self, p: PlanetProProfile, t_myr: float) -> tuple:
        """Оценка макроуровней 1-4 и Детектора противоречий Omega_физ."""
        L1 = self.fermi_dirac(p.metallicity_fe_h, -0.5, 0.3)
        
        p_uv = self.fermi_dirac(p.uv_flux_wm2, 0.02, 0.015)
        p_flare = self.fermi_dirac(1.0 - p.flare_activity, 0.5, 0.2)
        L2 = 0.5 * p_uv + 0.5 * p_flare

        # Остывание ядра + компенсация приливным резонансом и спутником
        dynamo = max(0.0, p.core_dynamo_ut * np.exp(-p.core_cooling_rate * t_myr))
        shield = dynamo + (p.orbital_resonance * 25.0) + (15.0 if p.has_large_moon else 0.0)
        p_mag = self.fermi_dirac(shield, 15.0, 8.0)
        p_tec = self.fermi_dirac(p.tectonics_idx + p.orbital_resonance * 0.4, 0.45, 0.2)
        
        # Проверка на изоляцию дна "льдом-VII" при сверхглубоком океане (>80 км)
        ice7_penalty = 0.45 if (p.ocean_depth_km > 80.0 and p.land_fraction < 0.05) else 1.0
        L3 = (0.5 * p_mag + 0.5 * p_tec) * ice7_penalty

        # Магнетизм метеоритов и качество нанопор (Уровни 4 и 5)
        p_imp_mag = self.fermi_dirac(p.meteorite_magnetism_mt, 25.0, 15.0)
        p_pores = self.fermi_dirac(p.pore_matrix_quality, 0.45, 0.2)
        L4_5_base = 0.45 * p_imp_mag + 0.55 * p_pores

        # Детектор противоречий Omega_физ
        omega = 1.0
        for val in [L1, L2, L3, L4_5_base]:
            if val < 50.0:
                w = min((50.0 / max(val, 1.0)) ** self.n, 3.0)
                omega *= (val / 50.0) ** w

        # Переключение в резервную нишу (терминатор или подледный океан)
        niche_mode = "Глобальный"
        if p.subsurface_ocean and p_tec > 60.0 and L2 < 30.0:
            omega = max(omega, 0.52)
            niche_mode = "Подледный океан (гидротермальный)"
        elif p.is_tidally_locked and L2 >= 40.0:
            omega = max(omega, 0.65)
            niche_mode = "Кольцо терминатора (сумеречный оазис)"

        macro_flow = (L1 / 70.0) * (L2 / 70.0) * (L3 / 70.0) * (L4_5_base / 70.0)
        return macro_flow, omega, L3, niche_mode

    def run_pro_simulation(self, p: PlanetProProfile, max_time_myr: int = 2000, dt: float = 2.0, seed: int = 42) -> Dict:
        rng = np.random.default_rng(seed)
        times = np.arange(0, max_time_myr + dt, dt)
        
        # Состояние по 3 зонам планеты: C(r, t) — сложность, M(r, t) — память кратеров
        C_zones = np.zeros(3)
        crater_memory = np.zeros(3)
        substrate_S = p.initial_phosphorus  # Запас свободного фосфора/сырья S(t)
        
        zone_mods = self.get_zone_modifiers(p)
        max_C_history = []
        substrate_history = []
        
        t1_reached: Optional[float] = None
        winning_zone: str = "—"
        triple_lock = False
        events = []

        for t in times:
            macro_flow, omega, L3_shield, niche_mode = self.evaluate_macro_physics(p, t)
            
            # 1. Динамика ресурса S(t): пополнение тектоникой и распад/захоронение
            ice7_block = 0.15 if (p.ocean_depth_km > 80.0 and p.land_fraction < 0.05) else 1.0
            s_replenish = 0.012 * p.tectonics_idx * ice7_block * dt
            substrate_S = min(2.5, substrate_S + s_replenish)

            # 2. Затухание памяти прошлых кратеров (интеграл Вольтерры)
            crater_memory *= np.exp(-0.02 * dt)

            # 3. Стохастические импульсы (Пуассоновские скачки: метеориты и вспышки)
            ev = rng.random()
            if ev < 0.02 * p.giant_shield_idx:
                # Удар богатого фосфором и магнетитом астероида в случайную зону
                target_z = rng.integers(0, 3)
                substrate_S += rng.uniform(0.15, 0.45)  # Вброс растворимого фосфора
                crater_memory[target_z] += rng.uniform(0.8, 1.8) # Запуск кратерного реактора
                C_zones[target_z] += rng.uniform(2.0, 6.0)
            elif ev > 0.993:
                # Деструктивный импульс (стерилизующий удар или супервспышка)
                shield_k = min(0.92, L3_shield / 110.0)
                damage = rng.uniform(25.0, 70.0) * (1.0 - shield_k)
                C_zones = np.maximum(0.0, C_zones - damage)
                if L3_shield < 10.0 and not triple_lock:
                    C_zones[:] = 0.0
                    events.append(f"t={t:.0f} млн лет: Сброс счетчика (потеря щита)")

            # 4. Уравнение реакции-диффузии с нелинейным автокатализом (C^alpha)
            # Лавинный эффект включается, когда сложность превышает 15 ед.
            coop_factor = np.where(C_zones > 15.0, (C_zones / 15.0) ** (p.autocatalysis_alpha - 1.0), 1.0)
            coop_factor = np.minimum(coop_factor, 2.5)  # Ограничение сверху

            # Ресурсный лимит (уравнение Михаэлиса-Ментен по субстрату S)
            resource_limitation = substrate_S / (substrate_S + 0.25)

            # Расчет синтеза в каждой из 3 зон с учетом памяти кратеров
            synthesis = (macro_flow * omega * zone_mods * (1.0 + crater_memory) * coop_factor * resource_limitation * 0.95) * dt
            
            # Термический и УФ распад (выше на экваторе при вспышках)
            decay_rates = np.array([0.004 * (1.0 + p.flare_activity), 0.002, 0.003])
            decay = decay_rates * C_zones * dt

            # Пространственная диффузия D * nabla^2 C между соседними зонами (0 <-> 1 <-> 2)
            diffusion = np.zeros(3)
            diffusion[0] = p.diffusion_coeff * (C_zones[1] - C_zones[0]) * dt
            diffusion[1] = p.diffusion_coeff * (C_zones[0] - 2*C_zones[1] + C_zones[2]) * dt
            diffusion[2] = p.diffusion_coeff * (C_zones[1] - C_zones[2]) * dt

            # Непрерывный стохастический шум (Винеровский процесс dW_t)
            wiener_noise = rng.normal(0.0, 0.15 * np.sqrt(dt), size=3) * np.sqrt(C_zones + 0.1)

            # Обновление сложности и списание затраченного фосфора S(t)
            C_zones = np.maximum(0.0, C_zones + synthesis - decay + diffusion + wiener_noise)
            substrate_S = max(0.01, substrate_S - np.sum(synthesis) * 0.0035)

            # 5. Проверка Тройного замка необратимости (Уровень 6)
            peak_c = float(np.max(C_zones))
            if peak_c >= I_CELL_THRESHOLD and not triple_lock:
                t1_reached = t
                triple_lock = True
                best_idx = int(np.argmax(C_zones))
                winning_zone = self.zone_names[best_idx]
                events.append(f"t={t:.1f} млн лет: ЗАПУСК T1! Очаг: [{winning_zone}], режим: {niche_mode}")

            max_C_history.append(peak_c)
            substrate_history.append(substrate_S)

        # 6. Уровень 7: Световой конус (D/c + z) и наблюдаемость биосигнатур
        t2_myr = (t1_reached + p.crust_buffer_myr) if t1_reached is not None else None
        light_lag = (p.distance_ly / 1e6) + self.cosmological_lookback_myr(p.redshift_z)
        obs_age = p.age_myr - light_lag

        if t2_myr is not None and obs_age >= t2_myr:
            k_spec = (1.0 - 0.65 * p.cloud_cover_idx) * (1.0 if p.is_transiting else 0.15)
            dist_f = min(1.0, (30.0 / max(p.distance_ly, 1.0))**2)
            obs_str = f"ВИДНЫ БИОСИГНАТУРЫ T2 (P_набл = {k_spec * dist_f * 100:.1f}%)"
        elif t1_reached is not None and obs_age >= t1_reached:
            obs_str = "РАННЯЯ БИОСФЕРА T1 (идет буферизация коры или лимит сырья S)"
        else:
            obs_str = "НЕТ ОБНАРУЖИМОЙ ЖИЗНИ"

        return {
            "name": p.name,
            "times": times,
            "max_C": np.array(max_C_history),
            "substrate": np.array(substrate_history),
            "T1": t1_reached,
            "T2": t2_myr,
            "zone": winning_zone,
            "obs_status": obs_str,
            "events": events
        }

# ==============================================================================
# 4. РЕЖИМ МОНТЕ-КАРЛО (1000 ПРОГОНОВ) + СОХРАНЕНИЕ ГРАФИКОВ (plt.savefig)
# ==============================================================================
def run_monte_carlo(simulator: IKDM7ProSimulator, planet: PlanetProProfile, n_runs: int = 1000, max_time_myr: int = 1500):
    """Запускает n_runs симуляций с разными сценариями ударов и вспышек."""
    t1_list = []
    zone_counts = {"Экватор/День": 0, "Терминатор/Лагуны": 0, "Полюс/Ночь": 0}
    sample_curves = []

    for i in range(n_runs):
        res = simulator.run_pro_simulation(planet, max_time_myr=max_time_myr, dt=4.0, seed=1000 + i)
        if res["T1"] is not None:
            t1_list.append(res["T1"])
            if res["zone"] in zone_counts:
                zone_counts[res["zone"]] += 1
        if i < 30:  # Сохраняем 30 траекторий для красивого веера на графике
            sample_curves.append((res["times"], res["max_C"]))

    prob_life = (len(t1_list) / n_runs) * 100.0
    median_t1 = float(np.median(t1_list)) if t1_list else None
    p10_t1 = float(np.percentile(t1_list, 10)) if t1_list else None
    p90_t1 = float(np.percentile(t1_list, 90)) if t1_list else None
    top_zone = max(zone_counts, key=zone_counts.get) if t1_list else "—"

    return {
        "name": planet.name,
        "prob_life": prob_life,
        "median_T1": median_t1,
        "range_T1": (p10_t1, p90_t1),
        "top_zone": top_zone,
        "curves": sample_curves
    }


import os
import pandas as pd

import urllib.request

# ==============================================================================
# 5. АВТОЗАГРУЗКА ИЗ NASA EXOPLANET ARCHIVE + ОТСЛЕЖИВАНИЕ РАУНДОВ ЖИЗНИ
# ==============================================================================
def download_nasa_catalog(save_path: str = "nasa_exoplanets.csv") -> bool:
    """Автоматически скачивает актуальную таблицу каменистых планет (R <= 2.6 R_Earth) из API NASA."""
    # TAP API запрос к NASA Exoplanet Archive (таблица pscomppars)
    tap_url = (
        "https://caltech.edu"
        "select+pl_name,sy_dist,st_age,st_met,pl_insol,st_teff,pl_rade,pl_orbeccen,pl_orbper,tran_flag+"
        "from+pscomppars+where+pl_rade+<=+2.6+and+sy_dist+is+not+null+order+by+sy_dist+asc"
        "&format=csv"
    )
    try:
        print("Подключение к NASA Exoplanet Archive API и загрузка каталога...")
        urllib.request.urlretrieve(tap_url, save_path)
        print(f"Каталог NASA успешно скачан и сохранен в '{save_path}'.")
        return True
    except Exception as e:
        print(f"[!] Не удалось скачать автоматически ({e}). Положите файл nasa_exoplanets.csv вручную.")
        return False


def track_life_rounds(simulator: IKDM7ProSimulator, p: PlanetProProfile, max_time_myr: int = 2000, dt: float = 2.0, seed: int = 42) -> List[str]:
    """
    Отслеживает все 'раунды' (волны) появления жизни на планете во времени:
    1) Первичный запуск в первом очаге (T1_round_1)
    2) Экспансию и независимый запуск в других зонах планеты (T1_round_2, T1_round_3)
    3) Повторное возрождение после катастрофических ударов.
    """
    rng = np.random.default_rng(seed)
    times = np.arange(0, max_time_myr + dt, dt)
    C_zones = np.zeros(3)
    crater_memory = np.zeros(3)
    substrate_S = p.initial_phosphorus
    zone_mods = simulator.get_zone_modifiers(p)
    
    zone_unlocked = [False, False, False]
    rounds_log = []

    for t in times:
        macro_flow, omega, L3_shield, _ = simulator.evaluate_macro_physics(p, t)
        ice7_block = 0.15 if (p.ocean_depth_km > 80.0 and p.land_fraction < 0.05) else 1.0
        substrate_S = min(2.5, substrate_S + 0.012 * p.tectonics_idx * ice7_block * dt)
        crater_memory *= np.exp(-0.02 * dt)

        ev = rng.random()
        if ev < 0.02 * p.giant_shield_idx:
            tz = rng.integers(0, 3)
            substrate_S += rng.uniform(0.15, 0.45)
            crater_memory[tz] += rng.uniform(0.8, 1.8)
            C_zones[tz] += rng.uniform(2.0, 6.0)
        elif ev > 0.993:
            shield_k = min(0.92, L3_shield / 110.0)
            C_zones = np.maximum(0.0, C_zones - rng.uniform(25.0, 70.0) * (1.0 - shield_k))
            # Если удар обрушил сложность в зоне ниже 20 ед., зона сбрасывается для нового раунда
            for z_idx in range(3):
                if zone_unlocked[z_idx] and C_zones[z_idx] < 20.0:
                    zone_unlocked[z_idx] = False
                    rounds_log.append(f"t={t:.0f} млн: Сброс зоны [{simulator.zone_names[z_idx]}] ударом")

        coop = np.minimum(np.where(C_zones > 15.0, (C_zones / 15.0) ** (p.autocatalysis_alpha - 1.0), 1.0), 2.5)
        res_lim = substrate_S / (substrate_S + 0.25)
        synthesis = (macro_flow * omega * zone_mods * (1.0 + crater_memory) * coop * res_lim * 0.95) * dt
        decay = np.array([0.004 * (1.0 + p.flare_activity), 0.002, 0.003]) * C_zones * dt

        diff = np.zeros(3)
        diff[0] = p.diffusion_coeff * (C_zones[1] - C_zones[0]) * dt
        diff[1] = p.diffusion_coeff * (C_zones[0] - 2*C_zones[1] + C_zones[2]) * dt
        diff[2] = p.diffusion_coeff * (C_zones[1] - C_zones[2]) * dt

        C_zones = np.maximum(0.0, C_zones + synthesis - decay + diff)
        substrate_S = max(0.01, substrate_S - np.sum(synthesis) * 0.0035)

        # Фиксируем каждый новый раунд преодоления порога 100 в каждой зоне
        for z_idx in range(3):
            if C_zones[z_idx] >= I_CELL_THRESHOLD and not zone_unlocked[z_idx]:
                zone_unlocked[z_idx] = True
                round_num = len([r for r in rounds_log if "Раунд" in r]) + 1
                rounds_log.append(f"Раунд {round_num} (t={t:.0f} млн лет): [{simulator.zone_names[z_idx]}]")

    return rounds_log


def load_nasa_csv_to_profiles(csv_path: str, max_planets: int = 250) -> List[PlanetProProfile]:
    """
    Читает реальный CSV из NASA Exoplanet Archive, удаляет дубликаты публикаций,
    честно рассчитывает реальный поток излучения по радиусу звезды и орбите
    и отбирает уникальные каменистые планеты/суперземли.
    """
    df = pd.read_csv(csv_path, comment="#", low_memory=False)

    # 1. Фильтруем по радиусу (до 2.6 R_Земли) и удаляем дубликаты планет (оставляем самые свежие данные)
    if "pl_rade" in df.columns:
        df = df[df["pl_rade"].notna() & (df["pl_rade"] <= 2.6)].copy()
    if "pl_name" in df.columns:
        df = df.drop_duplicates(subset=["pl_name"], keep="first")

    if "sy_dist" in df.columns:
        df = df.sort_values(by="sy_dist", ascending=True)

    df = df.head(max_planets)
    profiles: List[PlanetProProfile] = []

    for _, row in df.iterrows():
        name = str(row.get("pl_name", "Unknown"))
        dist_ly = (float(row["sy_dist"]) * 3.26156) if pd.notna(row.get("sy_dist")) else 100.0
        age_myr = (float(row["st_age"]) * 1000.0) if pd.notna(row.get("st_age")) else 4500.0
        met = float(row["st_met"]) if pd.notna(row.get("st_met")) else 0.0
        st_teff = float(row["st_teff"]) if pd.notna(row.get("st_teff")) else 5500.0
        st_rad = float(row["st_rad"]) if pd.notna(row.get("st_rad")) else 1.0
        sma_au = float(row["pl_orbsmax"]) if pd.notna(row.get("pl_orbsmax")) else None

        # Честный расчет потока излучения (в единицах земного S_Earth)
        if pd.notna(row.get("pl_insol")):
            insol = float(row["pl_insol"])
        elif sma_au is not None and sma_au > 0:
            # S / S_Earth = (R_star / R_sun)^2 * (T_star / 5778)^4 / a^2
            insol = (st_rad ** 2) * ((st_teff / 5778.0) ** 4) / (sma_au ** 2)
        else:
            insol = 50.0  # Если орбита неизвестна, исключаем ложный оптимизм

        # Жесткий термодинамический фильтр зоны жидкой воды (от 0.15 до 2.2 потока Земли)
        if insol > 2.2 or insol < 0.15:
            uv_flux = 0.0005  # Вне зоны обитаемости (кипящий ад или вечный лед)
        else:
            uv_flux = 0.05 * min(insol, 1.5) * (st_teff / 5778.0)

        flare_act = 0.45 if st_teff < 3800 else (0.15 if st_teff < 6200 else 0.65)
        rade = float(row["pl_rade"]) if pd.notna(row.get("pl_rade")) else 1.0
        ecc = float(row["pl_orbeccen"]) if pd.notna(row.get("pl_orbeccen")) else 0.05
        orb_days = float(row["pl_orbper"]) if pd.notna(row.get("pl_orbper")) else 365.0

        dynamo = 35.0 * (rade ** 1.2)
        tectonics = min(0.95, 0.5 + 0.3 * rade + 0.5 * ecc)
        is_locked = (orb_days < 45.0 and st_teff < 4200)
        ocean_km = 95.0 if rade > 1.75 else (10.0 if rade > 1.3 else 3.5)
        land_frac = 0.05 if rade > 1.75 else 0.30
        init_phos = 0.5 if rade > 1.75 else 1.1
        tran_flag = bool(row["tran_flag"] == 1) if pd.notna(row.get("tran_flag")) else True

        profiles.append(
            PlanetProProfile(
                name=name, age_myr=age_myr, distance_ly=dist_ly, metallicity_fe_h=met,
                uv_flux_wm2=uv_flux, flare_activity=flare_act, orbital_resonance=min(1.0, ecc * 3.0),
                is_tidally_locked=is_locked, core_dynamo_ut=dynamo, tectonics_idx=tectonics,
                initial_phosphorus=init_phos, ocean_depth_km=ocean_km, land_fraction=land_frac,
                has_large_moon=(not is_locked and rade >= 0.8), is_transiting=tran_flag
            )
        )
    return profiles



def plot_nasa_scatter(out_df: pd.DataFrame, output_img: str = "ikdm7_nasa_map.png"):
    plot_df = out_df[out_df["Distance_ly"] <= 500].copy()
    if plot_df.empty:
        plot_df = out_df.copy()

    fig, ax = plt.subplots(figsize=(12, 7))
    transiting = plot_df[plot_df["Is_Transiting"] == True]
    non_transiting = plot_df[plot_df["Is_Transiting"] == False]

    c_trans = transiting["Median_T1_Myr"].fillna(1500)
    c_nontrans = non_transiting["Median_T1_Myr"].fillna(1500)

    sc1 = ax.scatter(
        transiting["Distance_ly"], transiting["Life_Probability_%"],
        c=c_trans, cmap="viridis_r", marker="o", s=85, alpha=0.85,
        edgecolors="black", linewidth=0.7, label="Транзитные (доступны для JWST)"
    )
    sc2 = ax.scatter(
        non_transiting["Distance_ly"], non_transiting["Life_Probability_%"],
        c=c_nontrans, cmap="viridis_r", marker="^", s=95, alpha=0.85,
        edgecolors="black", linewidth=0.7, label="Нетранзитные (цели для телескопов HWO)"
    )

    cbar = plt.colorbar(sc1, ax=ax, pad=0.02)
    cbar.set_label("Медианное время запуска жизни T1 (млн лет)", fontsize=10)
    ax.axhline(50.0, color="crimson", linestyle="--", linewidth=1.3, alpha=0.8, label="Водораздел вероятности (50%)")

    top_targets = plot_df[plot_df["Life_Probability_%"] >= 50.0].head(12)
    for _, row in top_targets.iterrows():
        ax.annotate(
            row["Planet_Name"], (row["Distance_ly"], row["Life_Probability_%"]),
            xytext=(6, 4), textcoords="offset points", fontsize=8.5, fontweight="bold"
        )

    ax.set_title("Карта обитаемости ИКДМ-7 Pro: Вероятность жизни vs Дистанция от Земли (Каталог NASA)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Расстояние от Земли (световые годы)", fontsize=10)
    ax.set_ylabel("Вероятность запуска жизни по Монте-Карло (%)", fontsize=10)
    ax.set_ylim(-5, 108)
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.legend(loc="lower right", fontsize=9)
    plt.tight_layout()
    plt.savefig(output_img, dpi=300)
    print(f"Диаграмма 'Вероятность жизни vs Дистанция' сохранена в файл: {output_img}")
    plt.show()


def scan_nasa_catalog(csv_filename: str = "nasa_exoplanets.csv", max_planets: int = 250, mc_runs: int = 200):
    if not os.path.exists(csv_filename):
        if not download_nasa_catalog(csv_filename):
            return

    sim = IKDM7ProSimulator()
    profiles = load_nasa_csv_to_profiles(csv_filename, max_planets=max_planets)
    print(f"Загружено {len(profiles)} ближайших каменистых планет/суперземель из каталога NASA.")
    print(f"Запуск Монте-Карло ({mc_runs} сценариев на планету) и расчёт раундов эволюции...")

    results_table = []
    for idx, p in enumerate(profiles, 1):
        mc = run_monte_carlo(sim, p, n_runs=mc_runs, max_time_myr=1500)
        rounds = track_life_rounds(sim, p, max_time_myr=2000) if mc["prob_life"] > 20.0 else []
        rounds_summary = " -> ".join(rounds) if rounds else "Не запущено"

        results_table.append({
            "Planet_Name": p.name,
            "Distance_ly": round(p.distance_ly, 2),
            "Age_Myr": round(p.age_myr, 0),
            "Life_Probability_%": round(mc["prob_life"], 1),
            "Median_T1_Myr": round(mc["median_T1"], 1) if mc["median_T1"] is not None else None,
            "Main_Cradle_Zone": mc["top_zone"],
            "Evolution_Rounds": rounds_summary,
            "Is_Transiting": p.is_transiting
        })
        if idx % 50 == 0:
            print(f"  Обработано {idx} / {len(profiles)} планет...")

    out_df = pd.DataFrame(results_table)
    out_df = out_df.sort_values(by=["Life_Probability_%", "Distance_ly"], ascending=[False, True])
    out_df.to_csv("ikdm7_nasa_ranking.csv", index=False, encoding="utf-8-sig")

    print("\n" + "=" * 95)
    print("ТОП-15 САМЫХ ПЕРСПЕКТИВНЫХ ЭКЗОПЛАНЕТ NASA И ИХ РАУНДЫ ПОЯВЛЕНИЯ ЖИЗНИ")
    print("=" * 95)
    for _, r in out_df.head(15).iterrows():
        print(f"{r['Planet_Name']:18s} | Дист: {r['Distance_ly']:6.1f} св.л. | Шанс: {r['Life_Probability_%']:5.1f}% | T1: {str(r['Median_T1_Myr']):6s} млн лет")
        print(f"   Хронология раундов: {r['Evolution_Rounds']}")
    print("=" * 95)
    print("Полный рейтинг сохранен в файл: ikdm7_nasa_ranking.csv")
    plot_nasa_scatter(out_df, output_img="ikdm7_nasa_map.png")


# ==============================================================================
# 6. ТОЧКА ВХОДА В ПРОГРАММУ
# ==============================================================================
if __name__ == "__main__":
    scan_nasa_catalog("PS_2026.12.08_23.49.46.csv", max_planets=250, mc_runs=200)
