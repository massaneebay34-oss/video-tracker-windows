import cv2
import numpy as np
import json
import os

def compute_homography_with_distances(image_points, real_distances):
    """
    Calcule une matrice d'homographie compensant les déformations,
    en utilisant 4 points image et les distances réelles entre eux.
    """
    try:
        # Extraire les points dans l'ordre A-B-C-D
        pts_src = np.float32([
            image_points["A"],
            image_points["B"],
            image_points["C"],
            image_points["D"]
        ])
        
        # Vérifier que les points forment un quadrilatère valide (non croisé)
        def is_convex_quadrilateral(pts):
            def cross_product(o, a, b):
                return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
            
            cp1 = cross_product(pts[0], pts[1], pts[2])
            cp2 = cross_product(pts[1], pts[2], pts[3])
            cp3 = cross_product(pts[2], pts[3], pts[0])
            cp4 = cross_product(pts[3], pts[0], pts[1])
            
            # Pour un quadrilatère convexe, tous les produits vectoriels doivent être du même signe
            return (cp1 > 0 and cp2 > 0 and cp3 > 0 and cp4 > 0) or \
                   (cp1 < 0 and cp2 < 0 and cp3 < 0 and cp4 < 0)
        
        if not is_convex_quadrilateral(pts_src):
            return {
                "valid": False,
                "error": "Les points ne forment pas un quadrilatère convexe valide. Vérifiez l'ordre (A, B, C, D) et évitez les croisements."
            }
        
        # Calculer les distances en pixels pour information
        def pixel_distance(p1, p2):
            return float(np.sqrt((p2[0]-p1[0])**2 + (p2[1]-p1[1])**2))
        
        ab_px = pixel_distance(pts_src[0], pts_src[1])
        bc_px = pixel_distance(pts_src[1], pts_src[2])
        cd_px = pixel_distance(pts_src[2], pts_src[3])
        da_px = pixel_distance(pts_src[3], pts_src[0])
        
        # Calculer les échelles moyennes
        scale_x = (real_distances["AB"] / ab_px + real_distances["CD"] / cd_px) / 2
        scale_y = (real_distances["BC"] / bc_px + real_distances["DA"] / da_px) / 2
        
        # Créer les points destination (en mètres)
        # On utilise AB comme largeur et BC comme hauteur pour construire le rectangle cible
        pts_dst = np.float32([
            [0, 0],                                   # A (origine)
            [real_distances["AB"], 0],              # B
            [real_distances["AB"], real_distances["BC"]],  # C
            [0, real_distances["BC"]]              # D
        ])
        
        # Utiliser getPerspectiveTransform qui est plus précis pour exactement 4 points
        homography_matrix = cv2.getPerspectiveTransform(pts_src, pts_dst)
        
        if homography_matrix is None:
            # Fallback sur findHomography si nécessaire
            homography_matrix, _ = cv2.findHomography(pts_src, pts_dst, cv2.RANSAC, 5.0)
            
        if homography_matrix is None:
            raise Exception("Échec du calcul de la matrice d'homographie.")
        
        return {
            "homography_matrix": homography_matrix.tolist(),
            "scale_factors": {"x": float(scale_x), "y": float(scale_y)},
            "valid": True,
            "image_points": {k: [float(v[0]), float(v[1])] for k, v in image_points.items()},
            "real_distances": {k: float(v) for k, v in real_distances.items()},
            "world_points": {
                "A": [0.0, 0.0],
                "B": [float(real_distances["AB"]), 0.0],
                "C": [float(real_distances["AB"]), float(real_distances["BC"])],
                "D": [0.0, float(real_distances["BC"])]
            }
        }
        
    except Exception as e:
        import traceback
        print(f"Erreur dans compute_homography_with_distances: {e}")
        traceback.print_exc()
        return {
            "valid": False,
            "error": str(e)
        }

def save_calibration(data, output_path="calibration.json"):
    with open(output_path, "w") as f:
        json.dump(data, f, indent=2)

def load_calibration(output_path="calibration.json"):
    if not os.path.exists(output_path):
        return None
    with open(output_path, "r") as f:
        return json.load(f)