import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy.optimize import least_squares
from matplotlib.patches import Ellipse
import pandas as pd

# ============================================================================
# SECTION I: DATA LOADING
# ============================================================================

def load_data():
    """Load all required data files"""
    print("Loading data files...")
    
    # Load GNSS data
    gnss_data = np.loadtxt('GNSS_obs.txt', delimiter='\t', dtype=str)
    gnss_xy = gnss_data[:, 1:3].astype(float)
    
    # Load SBL data
    sbl_data = np.loadtxt('SBL_obs.txt', delimiter='\t', dtype=str)
    sbl_ranges = sbl_data[:, 1:5].astype(float)
    
    # Load USBL data
    usbl_data = np.loadtxt('USBL_obs.txt', delimiter='\t', dtype=str)
    usbl_range = usbl_data[:, 1].astype(float)
    usbl_theta_x = usbl_data[:, 2].astype(float)
    usbl_theta_y = usbl_data[:, 3].astype(float)
    
    # Load Gyro data
    gyro_data = np.loadtxt('Gyro_obs.txt', delimiter='\t', dtype=str)
    gyro_heading = gyro_data[:, 1].astype(float)
    
    # Load LBL noise
    lbl_noise_01 = np.loadtxt('LBL_noise_01.txt', delimiter='\t', dtype=str)
    lbl_noise_01_xy = lbl_noise_01[:, 1:3].astype(float)
    
    lbl_noise_02 = np.loadtxt('LBL_noise_02.txt', delimiter='\t', dtype=str)
    lbl_noise_02_xy = lbl_noise_02[:, 1:3].astype(float)
    
    print("Data loaded successfully!")
    return {
        'gnss': gnss_xy,
        'sbl': sbl_ranges,
        'usbl_range': usbl_range,
        'usbl_theta_x': usbl_theta_x,
        'usbl_theta_y': usbl_theta_y,
        'gyro': gyro_heading,
        'lbl_noise_01': lbl_noise_01_xy,
        'lbl_noise_02': lbl_noise_02_xy
    }

# ============================================================================
# SECTION III: SRF TO ABSOLUTE COORDINATES
# ============================================================================

# Sensor positions in SRF (meters)
SENSORS_SRF = {
    'GNSS': np.array([0, 20, 40]),
    'H1': np.array([-10, 5, -5]),
    'H2': np.array([10, 5, -5]),
    'H3': np.array([10, -5, -5]),
    'H4': np.array([-10, -5, -5]),
    'T': np.array([0, -20, -5])
}

def plot_srf_3d(sensors):
    """Plot sensor positions in 3D SRF frame"""
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    for name, pos in sensors.items():
        ax.scatter(pos[0], pos[1], pos[2], s=100, label=name)
        ax.text(pos[0], pos[1], pos[2], f'  {name}', fontsize=10)
    
    ax.set_xlabel('X_SRF (m)')
    ax.set_ylabel('Y_SRF (m)')
    ax.set_zlabel('Z_SRF (m)')
    ax.set_title('Sensor Positions in Ship Reference Frame (SRF)')
    ax.legend()
    ax.grid(True)
    plt.tight_layout()
    return fig

def plot_gnss_scatter(gnss_data):
    """Plot GNSS position scatter"""
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.scatter(gnss_data[:, 0], gnss_data[:, 1], alpha=0.5, s=20)
    ax.set_xlabel('Easting (m)')
    ax.set_ylabel('Northing (m)')
    ax.set_title('GNSS Position Scatter Plot')
    ax.grid(True)
    ax.axis('equal')
    plt.tight_layout()
    return fig

def compute_error_ellipse(data, n_std=2.447):
    """
    Compute error ellipse parameters
    n_std=2.447 gives 95% confidence interval
    """
    mean = np.mean(data, axis=0)
    cov = np.cov(data.T)
    
    # Eigenvalues and eigenvectors
    eigenvalues, eigenvectors = np.linalg.eig(cov)
    
    # Sort by eigenvalue
    order = eigenvalues.argsort()[::-1]
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]
    
    # Compute angle and semi-axes
    angle = np.degrees(np.arctan2(eigenvectors[1, 0], eigenvectors[0, 0]))
    width = 2 * n_std * np.sqrt(eigenvalues[0])
    height = 2 * n_std * np.sqrt(eigenvalues[1])
    
    std_x = np.sqrt(cov[0, 0])
    std_y = np.sqrt(cov[1, 1])
    
    return {
        'mean': mean,
        'cov': cov,
        'angle': angle,
        'width': width,
        'height': height,
        'std_x': std_x,
        'std_y': std_y,
        'semi_major': width/2,
        'semi_minor': height/2
    }

def plot_gnss_with_ellipse(gnss_data):
    """Plot GNSS scatter with error ellipse"""
    fig, ax = plt.subplots(figsize=(10, 8))
    
    ax.scatter(gnss_data[:, 0], gnss_data[:, 1], alpha=0.5, s=20, label='GNSS observations')
    
    ellipse_params = compute_error_ellipse(gnss_data)
    mean = ellipse_params['mean']
    
    # Plot mean
    ax.scatter(mean[0], mean[1], color='red', s=200, marker='x', linewidths=3, label='Mean position')
    
    # Plot error ellipse (95% confidence)
    ellipse = Ellipse(
        xy=mean,
        width=ellipse_params['width'],
        height=ellipse_params['height'],
        angle=ellipse_params['angle'],
        facecolor='none',
        edgecolor='red',
        linewidth=2,
        label='95% error ellipse'
    )
    ax.add_patch(ellipse)
    
    ax.set_xlabel('Easting (m)')
    ax.set_ylabel('Northing (m)')
    ax.set_title('GNSS Position with 95% Error Ellipse')
    ax.legend()
    ax.grid(True)
    ax.axis('equal')
    plt.tight_layout()
    
    return fig, ellipse_params

def analyze_gnss_accuracy(ellipse_params):
    """Analyze GNSS accuracy against ±1m requirement"""
    print("\n" + "="*60)
    print("GNSS ACCURACY ANALYSIS")
    print("="*60)
    print(f"Mean Easting:  {ellipse_params['mean'][0]:.3f} m")
    print(f"Mean Northing: {ellipse_params['mean'][1]:.3f} m")
    print(f"\nStandard Deviation X: {ellipse_params['std_x']:.3f} m")
    print(f"Standard Deviation Y: {ellipse_params['std_y']:.3f} m")
    print(f"\n95% Error Ellipse:")
    print(f"  Semi-major axis: {ellipse_params['semi_major']:.3f} m")
    print(f"  Semi-minor axis: {ellipse_params['semi_minor']:.3f} m")
    print(f"  Orientation: {ellipse_params['angle']:.2f}°")
    
    # Check if meets ±1m requirement
    meets_requirement = ellipse_params['semi_major'] <= 1.0
    print(f"\n{'✓' if meets_requirement else '✗'} Survey Requirement (±1m): {'SATISFIED' if meets_requirement else 'NOT SATISFIED'}")
    
    if not meets_requirement:
        print(f"  Semi-major axis ({ellipse_params['semi_major']:.3f} m) exceeds 1.0 m")
    
    print("="*60 + "\n")
    
    return meets_requirement

def compute_absolute_positions(gnss_data, sensors_srf):
    """Compute absolute positions of all sensors"""
    # Use mean GNSS position as reference
    gnss_mean = np.mean(gnss_data, axis=0)
    gnss_ellipse = compute_error_ellipse(gnss_data)
    
    # Assume Z_GNSS = 40m (from SRF table, antenna at 40m above SRF origin)
    # This represents height above water level
    gnss_3d = np.array([gnss_mean[0], gnss_mean[1], 40])
    
    absolute_positions = {}
    
    for name, pos_srf in sensors_srf.items():
        if name == 'GNSS':
            abs_pos = gnss_3d
        else:
            # Transform from SRF to absolute
            # Assuming no rotation (vessel heading aligned with North)
            abs_pos = gnss_3d + pos_srf
        
        absolute_positions[name] = abs_pos
    
    return absolute_positions, gnss_ellipse

def plot_2d_absolute_positions(absolute_positions, gnss_ellipse):
    """Plot 2D absolute positions with error ellipses"""
    fig, ax = plt.subplots(figsize=(12, 10))
    
    for name, pos in absolute_positions.items():
        ax.scatter(pos[0], pos[1], s=150, label=name)
        ax.text(pos[0]+1, pos[1]+1, name, fontsize=10, fontweight='bold')
        
        # Add error ellipse (assuming same as GNSS for all sensors)
        ellipse = Ellipse(
            xy=(pos[0], pos[1]),
            width=gnss_ellipse['width'],
            height=gnss_ellipse['height'],
            angle=gnss_ellipse['angle'],
            facecolor='none',
            edgecolor='gray',
            linewidth=1,
            alpha=0.5
        )
        ax.add_patch(ellipse)
    
    ax.set_xlabel('Easting (m)')
    ax.set_ylabel('Northing (m)')
    ax.set_title('2D Absolute Positions of Sensors with Error Ellipses')
    ax.legend()
    ax.grid(True)
    ax.axis('equal')
    plt.tight_layout()
    return fig

def plot_3d_absolute_positions(absolute_positions):
    """Plot 3D absolute positions"""
    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection='3d')
    
    for name, pos in absolute_positions.items():
        ax.scatter(pos[0], pos[1], pos[2], s=150, label=name)
        ax.text(pos[0], pos[1], pos[2], f'  {name}', fontsize=10)
    
    ax.set_xlabel('Easting (m)')
    ax.set_ylabel('Northing (m)')
    ax.set_zlabel('Height/Depth (m)')
    ax.set_title('3D Absolute Positions of Sensors')
    ax.legend()
    ax.grid(True)
    plt.tight_layout()
    return fig

# ============================================================================
# SECTION IV: SEABED TRANSPONDER POSITIONING (SBL)
# ============================================================================

def trilateration_3d(hydrophones, ranges):
    """
    Perform 3D trilateration to find transponder position
    hydrophones: dict with H1-H4 positions (3D arrays)
    ranges: array of ranges from H1-H4
    """
    def residuals(x, hydrophones, ranges):
        res = []
        for name in ['H1', 'H2', 'H3', 'H4']:
            h_pos = hydrophones[name]
            dist = np.linalg.norm(x - h_pos)
            idx = int(name[1]) - 1
            res.append(dist - ranges[idx])
        return res
    
    # Initial guess (mean of hydrophones)
    h_positions = np.array([hydrophones[f'H{i}'] for i in range(1, 5)])
    x0 = np.mean(h_positions, axis=0)
    x0[2] = -1350  # Approximate depth
    
    result = least_squares(residuals, x0, args=(hydrophones, ranges))
    return result.x

def compute_seabed_transponder(absolute_positions, sbl_ranges):
    """Compute seabed transponder position using SBL"""
    hydrophones = {f'H{i}': absolute_positions[f'H{i}'] for i in range(1, 5)}
    
    # Process all SBL observations
    transponder_positions = []
    
    for ranges in sbl_ranges:
        pos = trilateration_3d(hydrophones, ranges)
        transponder_positions.append(pos)
    
    transponder_positions = np.array(transponder_positions)
    
    # Compute statistics
    mean_pos = np.mean(transponder_positions, axis=0)
    std_pos = np.std(transponder_positions, axis=0)
    
    print("\n" + "="*60)
    print("SEABED TRANSPONDER POSITION (SBL)")
    print("="*60)
    print(f"Mean Position:")
    print(f"  X_ST = {mean_pos[0]:.3f} ± {std_pos[0]:.3f} m")
    print(f"  Y_ST = {mean_pos[1]:.3f} ± {std_pos[1]:.3f} m")
    print(f"  Z_ST = {mean_pos[2]:.3f} ± {std_pos[2]:.3f} m")
    print(f"  Depth = {abs(mean_pos[2]):.1f} m")
    print("="*60 + "\n")
    
    return transponder_positions, mean_pos, std_pos

def plot_seabed_transponder(transponder_positions, mean_pos):
    """Plot seabed transponder positions with error ellipse"""
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Scatter all estimates
    ax.scatter(transponder_positions[:, 0], transponder_positions[:, 1], 
               alpha=0.3, s=20, label='Position estimates')
    
    # Plot mean
    ax.scatter(mean_pos[0], mean_pos[1], color='red', s=200, 
               marker='x', linewidths=3, label='Mean position')
    
    # Error ellipse
    xy_positions = transponder_positions[:, :2]
    ellipse_params = compute_error_ellipse(xy_positions)
    
    ellipse = Ellipse(
        xy=(mean_pos[0], mean_pos[1]),
        width=ellipse_params['width'],
        height=ellipse_params['height'],
        angle=ellipse_params['angle'],
        facecolor='none',
        edgecolor='red',
        linewidth=2,
        label='95% error ellipse'
    )
    ax.add_patch(ellipse)
    
    ax.set_xlabel('Easting (m)')
    ax.set_ylabel('Northing (m)')
    ax.set_title('Seabed Transponder Position (SBL)')
    ax.legend()
    ax.grid(True)
    ax.axis('equal')
    plt.tight_layout()
    
    return fig

# ============================================================================
# SECTION V: ROV POSITIONING (USBL)
# ============================================================================

def compute_rov_positions(transceiver_pos, usbl_range, theta_x, theta_y, heading):
    """Compute ROV positions using USBL"""
    rov_positions = []
    
    # Match USBL and Gyro data (approximately)
    # USBL: every 2-3 seconds, Gyro: every 2 seconds
    # Simple approach: interpolate or use nearest
    
    for i in range(len(usbl_range)):
        r = usbl_range[i]
        tx = np.radians(theta_x[i])  # Angle from starboard (X-axis)
        ty = np.radians(theta_y[i])  # Angle from bow (Y-axis)
        
        # Get corresponding heading (nearest time)
        h_idx = min(i * len(heading) // len(usbl_range), len(heading)-1)
        alpha = np.radians(heading[h_idx])
        
        # USBL local coordinates (simplified)
        x_local = r * np.sin(tx)
        y_local = r * np.sin(ty)
        z_local = -np.sqrt(r**2 - x_local**2 - y_local**2)
        
        # Rotate by heading
        x_rot = x_local * np.cos(alpha) - y_local * np.sin(alpha)
        y_rot = x_local * np.sin(alpha) + y_local * np.cos(alpha)
        
        # Add transceiver position
        rov_pos = transceiver_pos + np.array([x_rot, y_rot, z_local])
        rov_positions.append(rov_pos)
    
    return np.array(rov_positions)

def plot_rov_trajectory(rov_positions):
    """Plot ROV trajectory"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # 2D trajectory
    ax1.plot(rov_positions[:, 0], rov_positions[:, 1], 'b-', linewidth=1, alpha=0.7)
    ax1.scatter(rov_positions[0, 0], rov_positions[0, 1], 
                c='green', s=200, marker='o', label='Start', zorder=5)
    ax1.scatter(rov_positions[-1, 0], rov_positions[-1, 1], 
                c='red', s=200, marker='s', label='End', zorder=5)
    ax1.set_xlabel('Easting (m)')
    ax1.set_ylabel('Northing (m)')
    ax1.set_title('ROV Trajectory (2D)')
    ax1.legend()
    ax1.grid(True)
    ax1.axis('equal')
    
    # Depth profile
    distances = np.cumsum(np.sqrt(np.sum(np.diff(rov_positions, axis=0)**2, axis=1)))
    distances = np.insert(distances, 0, 0)
    
    ax2.plot(distances, -rov_positions[:, 2], 'b-', linewidth=2)
    ax2.set_xlabel('Distance along track (m)')
    ax2.set_ylabel('Depth (m)')
    ax2.set_title('ROV Depth Profile')
    ax2.grid(True)
    ax2.invert_yaxis()
    
    plt.tight_layout()
    return fig

def compute_max_horizontal_range(max_range, depth):
    """Compute maximum horizontal distance"""
    max_horizontal = np.sqrt(max_range**2 - depth**2)
    print("\n" + "="*60)
    print("USBL MAXIMUM HORIZONTAL RANGE")
    print("="*60)
    print(f"Max slant range: {max_range} m")
    print(f"Water depth: {depth} m")
    print(f"Max horizontal distance: {max_horizontal:.1f} m")
    print("="*60 + "\n")
    return max_horizontal

def estimate_survey_time(pipeline_length, vessel_speed_knots, rov_speed_knots):
    """Estimate time needed for survey"""
    # Convert knots to m/s
    vessel_speed = vessel_speed_knots * 0.514444
    rov_speed = rov_speed_knots * 0.514444
    
    # Effective speed (assuming parallel movement)
    effective_speed = min(vessel_speed, rov_speed)
    
    # Time in hours
    time_hours = (pipeline_length * 1000) / effective_speed / 3600
    
    print("\n" + "="*60)
    print("SURVEY TIME ESTIMATION")
    print("="*60)
    print(f"Pipeline length: {pipeline_length} km")
    print(f"Vessel speed: {vessel_speed_knots} knots ({vessel_speed:.2f} m/s)")
    print(f"ROV speed: {rov_speed_knots} knots ({rov_speed:.2f} m/s)")
    print(f"Effective speed: {effective_speed:.2f} m/s")
    print(f"Estimated survey time: {time_hours:.2f} hours ({time_hours*60:.0f} minutes)")
    print("="*60 + "\n")
    
    return time_hours

# ============================================================================
# SECTION VI: LBL NETWORK DESIGN
# ============================================================================

def design_lbl_network(start_point, end_point, max_range=5000):
    """Design LBL transponder network"""
    # Pipeline parameters
    total_length = np.linalg.norm(end_point - start_point)
    direction = (end_point - start_point) / total_length
    
    # Perpendicular direction for offset
    perpendicular = np.array([-direction[1], direction[0]])
    
    # Spacing between transponders
    spacing = max_range * 0.7  # 70% of max range for overlap
    
    # Number of transponders needed
    n_transponders = int(np.ceil(total_length / spacing)) + 1
    
    # Create two parallel lines of transponders
    transponders = []
    offset = 1500  # meters offset from pipeline
    
    for i in range(n_transponders):
        progress = i * spacing / total_length
        if progress > 1.0:
            progress = 1.0
        
        center = start_point + progress * total_length * direction
        
        # Place transponders on both sides
        transponders.append(center + offset * perpendicular)
        transponders.append(center - offset * perpendicular)
    
    transponders = np.array(transponders)
    
    print("\n" + "="*60)
    print("LBL NETWORK DESIGN")
    print("="*60)
    print(f"Pipeline length: {total_length/1000:.2f} km")
    print(f"Max transponder range: {max_range/1000:.1f} km")
    print(f"Transponder spacing: {spacing/1000:.2f} km")
    print(f"Number of transponders: {len(transponders)}")
    print(f"Lateral offset: ±{offset} m")
    print("="*60 + "\n")
    
    return transponders, direction

def plot_lbl_network(transponders, start_point, end_point):
    """Plot LBL network design"""
    fig, ax = plt.subplots(figsize=(14, 10))
    
    # Plot pipeline
    ax.plot([start_point[0], end_point[0]], 
            [start_point[1], end_point[1]], 
            'k--', linewidth=3, label='Planned pipeline')
    
    # Plot transponders
    ax.scatter(transponders[:, 0], transponders[:, 1], 
               s=200, c='red', marker='^', 
               edgecolors='black', linewidth=2,
               label='LBL Transponders', zorder=5)
    
    # Add transponder numbers
    for i, t in enumerate(transponders):
        ax.text(t[0]+100, t[1]+100, f'T{i+1}', fontsize=8)
    
    # Add coverage circles (illustrative)
    for t in transponders[::2]:  # Plot every other to avoid clutter
        circle = plt.Circle((t[0], t[1]), 5000, 
                           color='blue', fill=False, 
                           alpha=0.2, linestyle=':')
        ax.add_patch(circle)
    
    ax.set_xlabel('Easting (m)')
    ax.set_ylabel('Northing (m)')
    ax.set_title('LBL Transponder Network Design')
    ax.legend()
    ax.grid(True)
    ax.axis('equal')
    plt.tight_layout()
    
    return fig

# ============================================================================
# SECTION VII: LBL CALIBRATION
# ============================================================================

def perform_lbl_calibration(transponders, noise_01, noise_02):
    """Perform LBL calibration with box-in method"""
    # Select first two transponders for calibration
    cal_indices = [0, 1]
    
    print("\n" + "="*60)
    print("LBL CALIBRATION")
    print("="*60)
    print(f"Calibrating transponders: T1 and T2")
    print(f"Box-in method applied")
    
    # Apply noise to calibrated transponders
    calibrated_transponders = transponders.copy()
    
    # Add noise (use mean of noise samples)
    noise_mean_01 = np.mean(noise_01, axis=0)
    noise_mean_02 = np.mean(noise_02, axis=0)
    
    calibrated_transponders[0, :2] += noise_mean_01
    calibrated_transponders[1, :2] += noise_mean_02
    
    print(f"\nNoise applied to T1: ({noise_mean_01[0]:.3f}, {noise_mean_01[1]:.3f}) m")
    print(f"Noise applied to T2: ({noise_mean_02[0]:.3f}, {noise_mean_02[1]:.3f}) m")
    
    # Compute error ellipses
    ellipse_01 = compute_error_ellipse(noise_01)
    ellipse_02 = compute_error_ellipse(noise_02)
    
    print(f"\nT1 error ellipse: {ellipse_01['semi_major']:.3f} m × {ellipse_01['semi_minor']:.3f} m")
    print(f"T2 error ellipse: {ellipse_02['semi_major']:.3f} m × {ellipse_02['semi_minor']:.3f} m")
    
    # Check accuracy
    meets_req_01 = ellipse_01['semi_major'] <= 1.0
    meets_req_02 = ellipse_02['semi_major'] <= 1.0
    
    print(f"\n{'✓' if meets_req_01 else '✗'} T1 meets ±1m requirement")
    print(f"{'✓' if meets_req_02 else '✗'} T2 meets ±1m requirement")
    print("="*60 + "\n")
    
    return calibrated_transponders, [ellipse_01, ellipse_02]

def plot_lbl_calibration(original_transponders, calibrated_transponders, 
                         ellipses, start_point, end_point):
    """Plot LBL network with calibration errors"""
    fig, ax = plt.subplots(figsize=(14, 10))
    
    # Plot pipeline
    ax.plot([start_point[0], end_point[0]], 
            [start_point[1], end_point[1]], 
            'k--', linewidth=3, label='Planned pipeline')
    
    # Plot original transponders
    ax.scatter(original_transponders[:, 0], original_transponders[:, 1], 
               s=150, c='lightgray', marker='^', 
               edgecolors='black', linewidth=1,
               label='Original positions', alpha=0.5)
    
    # Plot calibrated transponders
    ax.scatter(calibrated_transponders[:, 0], calibrated_transponders[:, 1], 
               s=200, c='red', marker='^', 
               edgecolors='black', linewidth=2,
               label='Calibrated positions', zorder=5)
    
    # Plot error ellipses for calibrated transponders
    for i, ellipse_params in enumerate(ellipses):
        ellipse = Ellipse(
            xy=(calibrated_transponders[i, 0], calibrated_transponders[i, 1]),
            width=ellipse_params['width'],
            height=ellipse_params['height'],
            angle=ellipse_params['angle'],
            facecolor='yellow',
            edgecolor='red',
            linewidth=2,
            alpha=0.3
        )
        ax.add_patch(ellipse)
    
    ax.set_xlabel('Easting (m)')
    ax.set_ylabel('Northing (m)')
    ax.set_title('LBL Network with Calibration Errors')
    ax.legend()
    ax.grid(True)
    ax.axis('equal')
    plt.tight_layout()
    
    return fig

# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """Main execution function"""
    print("\n" + "="*60)
    print("SUBSEA POSITIONING ANALYSIS")
    print("GD4111 Offshore Positioning - Assignment 2.4")
    print("="*60 + "\n")
    
    # Load data
    data = load_data()
    
    # ========================================================================
    # SECTION III: SRF TO ABSOLUTE COORDINATES
    # ========================================================================
    print("\n### SECTION III: SRF TO ABSOLUTE COORDINATES ###\n")
    
    # 1. Plot SRF 3D
    fig1 = plot_srf_3d(SENSORS_SRF)
    plt.savefig('01_SRF_3D.png', dpi=150, bbox_inches='tight')
    print("✓ Saved: 01_SRF_3D.png")
    
    # 2. Plot GNSS scatter
    fig2 = plot_gnss_scatter(data['gnss'])
    plt.savefig('02_GNSS_Scatter.png', dpi=150, bbox_inches='tight')
    print("✓ Saved: 02_GNSS_Scatter.png")
    
    # 3. GNSS with error ellipse
    fig3, gnss_ellipse = plot_gnss_with_ellipse(data['gnss'])
    plt.savefig('03_GNSS_Error_Ellipse.png', dpi=150, bbox_inches='tight')
    print("✓ Saved: 03_GNSS_Error_Ellipse.png")
    
    # 4. Analyze accuracy
    meets_requirement = analyze_gnss_accuracy(gnss_ellipse)
    
    # 5. Compute absolute positions
    absolute_positions, _ = compute_absolute_positions(data['gnss'], SENSORS_SRF)
    
    print("\nAbsolute Sensor Positions:")
    for name, pos in absolute_positions.items():
        print(f"  {name}: E={pos[0]:.3f}, N={pos[1]:.3f}, Z={pos[2]:.3f}")
    
    # 6. Plot 2D absolute
    fig4 = plot_2d_absolute_positions(absolute_positions, gnss_ellipse)
    plt.savefig('04_Absolute_Positions_2D.png', dpi=150, bbox_inches='tight')
    print("✓ Saved: 04_Absolute_Positions_2D.png")
    
    # 7. Plot 3D absolute
    fig5 = plot_3d_absolute_positions(absolute_positions)
    plt.savefig('05_Absolute_Positions_3D.png', dpi=150, bbox_inches='tight')
    print("✓ Saved: 05_Absolute_Positions_3D.png")
    
    # ========================================================================
    # SECTION IV: SEABED TRANSPONDER POSITIONING
    # ========================================================================
    print("\n### SECTION IV: SEABED TRANSPONDER POSITIONING ###\n")
    
    transponder_positions, mean_st, std_st = compute_seabed_transponder(
        absolute_positions, data['sbl']
    )
    
    fig6 = plot_seabed_transponder(transponder_positions, mean_st)
    plt.savefig('06_Seabed_Transponder.png', dpi=150, bbox_inches='tight')
    print("✓ Saved: 06_Seabed_Transponder.png")
    
    # ========================================================================
    # SECTION V: ROV POSITIONING
    # ========================================================================
    print("\n### SECTION V: ROV POSITIONING ###\n")
    
    rov_positions = compute_rov_positions(
        absolute_positions['T'],
        data['usbl_range'],
        data['usbl_theta_x'],
        data['usbl_theta_y'],
        data['gyro']
    )
    
    fig7 = plot_rov_trajectory(rov_positions)
    plt.savefig('07_ROV_Trajectory.png', dpi=150, bbox_inches='tight')
    print("✓ Saved: 07_ROV_Trajectory.png")
    
    # Maximum horizontal range
    water_depth = 1350
    max_horizontal = compute_max_horizontal_range(3000, water_depth)
    
    # Survey time estimation
    survey_time = estimate_survey_time(21.3, 10, 2)
    
    # ========================================================================
    # SECTION VI: LBL NETWORK DESIGN
    # ========================================================================
    print("\n### SECTION VI: LBL NETWORK DESIGN ###\n")
    
    start_point = np.array([162000, 9141000])
    end_point = np.array([182500, 9131500])
    
    transponders, pipeline_dir = design_lbl_network(start_point, end_point)
    
    fig8 = plot_lbl_network(transponders, start_point, end_point)
    plt.savefig('08_LBL_Network_Design.png', dpi=150, bbox_inches='tight')
    print("✓ Saved: 08_LBL_Network_Design.png")
    
    # ========================================================================
    # SECTION VII: LBL CALIBRATION
    # ========================================================================
    print("\n### SECTION VII: LBL CALIBRATION ###\n")
    
    calibrated_transponders, ellipses = perform_lbl_calibration(
        transponders,
        data['lbl_noise_01'],
        data['lbl_noise_02']
    )
    
    fig9 = plot_lbl_calibration(
        transponders, calibrated_transponders, 
        ellipses, start_point, end_point
    )
    plt.savefig('09_LBL_Calibration.png', dpi=150, bbox_inches='tight')
    print("✓ Saved: 09_LBL_Calibration.png")
    
    # ========================================================================
    # FINAL SUMMARY
    # ========================================================================
    print("\n" + "="*60)
    print("ANALYSIS COMPLETE")
    print("="*60)
    print("\nGenerated files:")
    print("  01_SRF_3D.png")
    print("  02_GNSS_Scatter.png")
    print("  03_GNSS_Error_Ellipse.png")
    print("  04_Absolute_Positions_2D.png")
    print("  05_Absolute_Positions_3D.png")
    print("  06_Seabed_Transponder.png")
    print("  07_ROV_Trajectory.png")
    print("  08_LBL_Network_Design.png")
    print("  09_LBL_Calibration.png")
    print("\nKey Results:")
    print(f"  GNSS meets ±1m requirement: {'Yes' if meets_requirement else 'No'}")
    print(f"  Seabed depth: {abs(mean_st[2]):.1f} m")
    print(f"  ROV survey distance: {np.sum(np.linalg.norm(np.diff(rov_positions, axis=0), axis=1)):.1f} m")
    print(f"  Max USBL horizontal range: {max_horizontal:.1f} m")
    print(f"  Estimated survey time: {survey_time:.2f} hours")
    print(f"  Number of LBL transponders: {len(transponders)}")
    print("="*60 + "\n")
    
    plt.show()

if __name__ == "__main__":
    main()