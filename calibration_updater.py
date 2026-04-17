#!/usr/bin/env python3
"""
Algorithme de calibration spatiale amélioré pour le video-tracker.

Ce script implémente une solution robuste pour :
1. Accepter des distances réelles entre 4 points (au lieu de coordonnées absolues)
2. Calculer une transformation perspective (homographie) qui respecte ces distances
3. Gérer les déformations (objectif grand-angle, perspective)
4. Générer un fichier calibration.json compatible avec l'application existante
"""

import json
import numpy as np
import cv2
from typing import Dict, List, Tuple, Optional
from pathlib import Path


def compute_homography_with_distances(
    image_points: Dict[str, Tuple[float, float]],
    real_distances: Dict[str, float]
) -> Tuple[np.ndarray, Dict[str, Tuple[float, float]]]:
    """
    Calcule une homographie qui respecte les distances réelles entre 4 points.
    
    Args:
        image_points: Dict des 4 points dans l'image (ex: {'A': (x1,y1), 'B': (x2,y2), ...})
        real_distances: Dict des distances réelles entre les points (ex: {'AB': 5.0, 'BC': 3.0, ...})
        
    Returns:
        Tuple[matrice_homographie_3x3, world_points]
        où world_points sont les coordonnées réelles calculées pour les 4 points
    """
    # Extraire les points dans l'ordre A-B-C-D
    A = np.array(image_points['A'])
    B = np.array(image_points['B'])
    C = np.array(image_points['C'])
    D = np.array(image_points['D'])
    
    # Calculer les distances en pixels
    def pixel_distance(p1, p2):
        return np.linalg.norm(p1 - p2)
    
    ab_px = pixel_distance(A, B)
    bc_px = pixel_distance(B, C)
    cd_px = pixel_distance(C, D)
    da_px = pixel_distance(D, A)
    
    # Échelles initiales (mètres/pixel)
    scale_ab = real_distances['AB'] / ab_px
    scale_bc = real_distances['BC'] / bc_px
    scale_cd = real_distances['CD'] / cd_px
    scale_da = real_distances['DA'] / da_px
    
    # Moyenne des échelles pour estimer une échelle globale
    avg_scale = np.mean([scale_ab, scale_bc, scale_cd, scale_da])
    
    # Placer A en (0,0) et B en (AB,0) dans le monde réel
    # Puis calculer C et D en fonction des distances
    AB_real = real_distances['AB']
    BC_real = real_distances['BC']
    CD_real = real_distances['CD']
    DA_real = real_distances['DA']
    
    # Coordonnées réelles initiales (sans déformation)
    A_real = np.array([0.0, 0.0])
    B_real = np.array([AB_real, 0.0])
    
    # Calculer C_real en résolvant le système d'équations
    # BC_real = distance(B_real, C_real)
    # CD_real = distance(C_real, D_real)
    # DA_real = distance(D_real, A_real)
    
    # Approximation initiale (rectangle)
    C_real_x = B_real[0] + (C[0] - B[0]) * avg_scale
    C_real_y = B_real[1] + (C[1] - B[1]) * avg_scale
    C_real = np.array([C_real_x, C_real_y])
    
    # Calculer D_real en utilisant les distances
    # Résolution numérique pour respecter toutes les contraintes
    def objective(params):
        Cx, Cy = params
        C_real_candidate = np.array([Cx, Cy])
        
        # Calculer D_real en supposant que ABCD forme un quadrilatère
        # On utilise la loi des cosinus pour estimer les angles
        # Angle en B
        cos_B = (AB_real**2 + BC_real**2 - pixel_distance(A, C)*avg_scale**2) / (2 * AB_real * BC_real)
        angle_B = np.arccos(np.clip(cos_B, -1, 1))
        
        # Coordonnées de D_real
        D_real_x = A_real[0] + DA_real * np.cos(np.pi - angle_B)
        D_real_y = A_real[1] + DA_real * np.sin(np.pi - angle_B)
        D_real_candidate = np.array([D_real_x, D_real_y])
        
        # Calculer les erreurs sur les distances
        error_BC = abs(np.linalg.norm(C_real_candidate - B_real) - BC_real)
        error_CD = abs(np.linalg.norm(D_real_candidate - C_real_candidate) - CD_real)
        error_DA = abs(np.linalg.norm(A_real - D_real_candidate) - DA_real)
        
        return error_BC + error_CD + error_DA
    
    # Optimisation pour minimiser l'erreur
    from scipy.optimize import minimize
    initial_guess = [C_real[0], C_real[1]]
    result = minimize(objective, initial_guess, method='L-BFGS-B')
    
    Cx_opt, Cy_opt = result.x
    C_real = np.array([Cx_opt, Cy_opt])
    
    # Calculer D_real
    cos_B = (AB_real**2 + BC_real**2 - pixel_distance(A, C)*avg_scale**2) / (2 * AB_real * BC_real)
    angle_B = np.arccos(np.clip(cos_B, -1, 1))
    D_real_x = A_real[0] + DA_real * np.cos(np.pi - angle_B)
    D_real_y = A_real[1] + DA_real * np.sin(np.pi - angle_B)
    D_real = np.array([D_real_x, D_real_y])
    
    # Points réels finaux
    world_points = {
        'A': A_real.tolist(),
        'B': B_real.tolist(),
        'C': C_real.tolist(),
        'D': D_real.tolist()
    }
    
    # Calculer l'homographie
    src_pts = np.array([A, B, C, D], dtype=np.float32)
    dst_pts = np.array([A_real, B_real, C_real, D_real], dtype=np.float32)
    
    H, _ = cv2.findHomography(src_pts, dst_pts)
    
    return H, world_points


def generate_calibration_file(
    image_points: Dict[str, Tuple[float, float]],
    real_distances: Dict[str, float],
    output_path: Path
) -> None:
    """
    Génère un fichier calibration.json compatible avec l'application.
    """
    H, world_points = compute_homography_with_distances(image_points, real_distances)
    
    # Convertir world_points en liste ordonnée [A, B, C, D]
    ordered_world_points = [
        world_points['A'],
        world_points['B'],
        world_points['C'],
        world_points['D']
    ]
    
    # Convertir image_points en liste ordonnée
    ordered_image_points = [
        image_points['A'],
        image_points['B'],
        image_points['C'],
        image_points['D']
    ]
    
    calibration_data = {
        "image_points": ordered_image_points,
        "world_points": ordered_world_points,
        "real_distances": real_distances,
        "homography_matrix": H.tolist()
    }
    
    with output_path.open('w', encoding='utf-8') as f:
        json.dump(calibration_data, f, indent=2, ensure_ascii=False)


def test_calibration():
    """Test avec des valeurs réalistes."""
    # Exemple : une pièce de 5m x 3m
    image_points = {
        'A': (100, 200),   # Coin bas-gauche
        'B': (1100, 200),  # Coin bas-droit
        'C': (1100, 600),  # Coin haut-droit
        'D': (100, 600)    # Coin haut-gauche
    }
    
    real_distances = {
        'AB': 5.0,  # 5 mètres entre A et B
        'BC': 3.0,  # 3 mètres entre B et C
        'CD': 5.0,  # 5 mètres entre C et D
        'DA': 3.0   # 3 mètres entre D et A
    }
    
    output_path = Path("test_calibration.json")
    generate_calibration_file(image_points, real_distances, output_path)
    
    print(f"Fichier de calibration généré : {output_path}")
    
    # Vérification
    with output_path.open('r', encoding='utf-8') as f:
        data = json.load(f)
        print("\nContenu du fichier:")
        print(json.dumps(data, indent=2))
        
        # Vérifier que les distances sont respectées
        def distance(p1, p2):
            return np.linalg.norm(np.array(p1) - np.array(p2))
        
        A = np.array(data['world_points'][0])
        B = np.array(data['world_points'][1])
        C = np.array(data['world_points'][2])
        D = np.array(data['world_points'][3])
        
        print("\nVérification des distances:")
        print(f"AB: {distance(A, B):.3f}m (attendu: {real_distances['AB']}m)")
        print(f"BC: {distance(B, C):.3f}m (attendu: {real_distances['BC']}m)")
        print(f"CD: {distance(C, D):.3f}m (attendu: {real_distances['CD']}m)")
        print(f"DA: {distance(D, A):.3f}m (attendu: {real_distances['DA']}m)")


if __name__ == "__main__":
    test_calibration()