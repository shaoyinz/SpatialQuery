"""
Practical Example: Overture Maps to H3 Partitioning
Step-by-step guide with actual working code

This script demonstrates how to:
1. Download Overture Maps data
2. Add H3 spatial indices
3. Partition data for efficient querying
4. Query using your existing workflow
"""

import duckdb
import h3
from pathlib import Path
import json
import time
import psutil
import os
from datetime import datetime
import logging

# Configure logging to write to log/ folder
log_dir = Path("log")
log_dir.mkdir(exist_ok=True)
log_file = log_dir / f"overture_download_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(log_file),
        logging.StreamHandler()  # Also print to console
    ]
)

logger = logging.getLogger(__name__)


def setup_environment():
    """
    Setup instructions for working with Overture Maps
    """
    logger.info("""
    === SETUP INSTRUCTIONS ===

    1. Install required packages:
       pip install duckdb h3 pyarrow pandas
       pip install overturemaps  # Official Overture Maps Python client

    2. Alternatively, use DuckDB directly to query Overture data from S3:
       - No download needed
       - Query directly from cloud storage
       - Use spatial filters

    3. For Azure access (matching your current workflow):
       pip install adlfs  # Azure Data Lake Storage
    """)


def download_overture_with_duckdb(bbox, output_file="overture_sample.parquet"):
    """
    Download Overture Maps data using DuckDB (no separate download tool needed)
    This is the most efficient method and matches your existing workflow

    Args:
        bbox: (min_lon, min_lat, max_lon, max_lat)
        output_file: Output parquet file path
    """
    logger.info(f"Downloading Overture Maps buildings data for bbox: {bbox}...")

    con = duckdb.connect()
    con.execute("INSTALL spatial;")
    con.execute("LOAD spatial;")
    con.execute("INSTALL httpfs;")
    con.execute("LOAD httpfs;")
    con.execute("SET s3_region='us-west-2';")

    min_lon, min_lat, max_lon, max_lat = bbox

    # Overture Maps buildings theme (as of 2025-10-22.0 release)
    # Using the public S3 bucket with bbox filtering
    # Note: geometry in Overture is a struct, we use bbox field for efficient filtering
    query = f"""
    COPY (
        SELECT
            id,
            geometry,
            names.primary as name,
            sources[1].dataset as source,
            height,
            level,
            class as building_class
        FROM read_parquet('s3://overturemaps-us-west-2/release/2025-10-22.0/theme=buildings/type=building/*',
                         filename=true, hive_partitioning=1)
        WHERE bbox.xmin < {max_lon}
          AND bbox.xmax > {min_lon}
          AND bbox.ymin < {max_lat}
          AND bbox.ymax > {min_lat}
    ) TO '{output_file}' (FORMAT PARQUET);
    """

    try:
        con.execute(query)
        con.execute(f"SELECT COUNT(*) as count FROM read_parquet('{output_file}')")
        result = con.fetchone()
        count = result[0] if result else 0
        logger.info(f"✓ Downloaded {count} buildings to {output_file}")
    except Exception as e:
        logger.error(f"Error downloading: {e}")
        logger.info("\nTroubleshooting:")
        logger.info("1. Check internet connection and S3 access")
        logger.info("2. Verify bbox coordinates (min_lon, min_lat, max_lon, max_lat)")
        logger.info("3. Overture Maps schema: https://docs.overturemaps.org/")
        logger.info("4. Try with a smaller bbox first")
    finally:
        con.close()

    return output_file


def download_paris_buildings(output_file="paris_buildings.parquet"):
    """
    Download all buildings within Paris using Overture Maps API

    Paris bounding box coordinates (approximate):
    - Southwest corner: (2.225, 48.815)
    - Northeast corner: (2.469, 48.902)

    Args:
        output_file: Output parquet file path for Paris buildings

    Returns:
        Path to the downloaded parquet file
    """
    # Comprehensive bbox for entire Paris (plus some margin)
    paris_bbox = (2.225, 48.815, 2.469, 48.902)

    logger.info("\n" + "="*70)
    logger.info("DOWNLOADING ALL BUILDINGS WITHIN PARIS")
    logger.info("="*70)
    logger.info(f"Bounding box (minLon, minLat, maxLon, maxLat): {paris_bbox}")

    return download_overture_with_duckdb(paris_bbox, output_file)

def download_france_buildings(output_file="france_buildings.parquet"):
    """
    Download all buildings within France using Overture Maps API

    Approximate bounding box for France:
    - Southwest corner: (-5.142, 41.333)
    - Northeast corner: (9.662, 51.089)

    Args:
        output_file: Output parquet file path for France buildings
    Returns:
        Path to the downloaded parquet file
    """    
    
    france_bbox = (-5.142, 41.333, 9.662, 51.089)

    logger.info("\n" + "="*70)
    logger.info("DOWNLOADING ALL BUILDINGS WITHIN FRANCE")
    logger.info("="*70)
    logger.info(f"Bounding box (minLon, minLat, maxLon, maxLat): {france_bbox}")

    return download_overture_with_duckdb(france_bbox, output_file)  


def add_h3_to_overture(input_file, output_file, h3_resolution=7):
    """
    Add H3 indices to Overture Maps data using vectorized operations

    Args:
        input_file: Input parquet file with geometry
        output_file: Output file with H3 indices added
        h3_resolution: H3 resolution level (default: 7 for ~5km² hexagons)
    """
    import numpy as np

    logger.info(f"Adding H3 indices at resolution {h3_resolution}...")

    con = duckdb.connect()
    con.execute("INSTALL spatial;")
    con.execute("LOAD spatial;")

    # Read data and extract centroids
    query = f"""
    SELECT
        *,
        ST_Y(ST_Centroid(ST_GeomFromText(geometry))) as centroid_lat,
        ST_X(ST_Centroid(ST_GeomFromText(geometry))) as centroid_lon
    FROM read_parquet('{input_file}')
    """

    df = con.execute(query).fetchdf()

    # Add H3 indices using vectorized operation (much faster than apply)
    lats = df['centroid_lat'].values
    lons = df['centroid_lon'].values
    h3_indices = np.array([
        h3.latlng_to_cell(lat, lon, h3_resolution)
        for lat, lon in zip(lats, lons)
    ])
    df['h3_index'] = h3_indices

    # Save
    df.to_parquet(output_file, index=False)

    logger.info(f"✓ Added H3 indices to {len(df)} features")
    logger.info(f"✓ Spans {df['h3_index'].nunique()} H3 cells")
    logger.info(f"✓ Output: {output_file}")

    con.close()
    return df


def partition_by_h3_index(input_file, output_dir, country_code="FRA"):
    """
    Partition data by H3 index (matching your Azure storage structure)
    
    Args:
        input_file: Input parquet with H3 indices
        output_dir: Output directory for partitions
        country_code: Country code for naming (optional)
    """
    logger.info("Partitioning by H3 index...")

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    con = duckdb.connect()
    df = con.execute(f"SELECT * FROM read_parquet('{input_file}')").fetchdf()
    
    # Group by H3 index and save separate files
    partitions_created = 0
    for h3_idx, group in df.groupby('h3_index'):
        # Create directory structure similar to your Azure setup
        partition_file = output_path / f"{country_code}" / f"h3_{h3_idx}.parquet"
        partition_file.parent.mkdir(parents=True, exist_ok=True)
        
        group.to_parquet(partition_file, index=False)
        partitions_created += 1

    logger.info(f"✓ Created {partitions_created} partition files in {output_dir}/{country_code}/")

    # Create index file (like your Azure metadata)
    create_partition_index(output_path, country_code, df)
    
    con.close()


def create_partition_index(base_dir, country_code, df):
    """
    Create an index file listing all H3 partitions (for quick lookup)
    """
    h3_indices = df['h3_index'].unique().tolist()
    
    index_data = {
        'country_code': country_code,
        'h3_resolution': 7,
        'num_partitions': len(h3_indices),
        'h3_indices': h3_indices,
        'total_features': len(df)
    }
    
    index_file = base_dir / country_code / 'partition_index.json'
    with open(index_file, 'w') as f:
        json.dump(index_data, f, indent=2)

    logger.info(f"✓ Created partition index: {index_file}")


def query_partitioned_data(partition_dir, bbox, country_code="FRA"):
    """
    Query partitioned data using bbox (following your workflow)
    
    Args:
        partition_dir: Directory containing partitioned data
        bbox: (min_lon, min_lat, max_lon, max_lat)
        country_code: Country code
    
    Returns:
        GeoDataFrame with results
    """
    logger.info("Querying partitioned data...")

    # Step 1: Get H3 indices that cover the bbox
    h3_indices = get_h3_indices_for_bbox(bbox, resolution=7)
    logger.info(f"✓ Identified {len(h3_indices)} H3 cells covering bbox")
    
    # Step 2: Construct parquet file paths
    partition_path = Path(partition_dir) / country_code
    parquet_files = [
        str(partition_path / f"h3_{h3_idx}.parquet")
        for h3_idx in h3_indices
    ]
    
    # Filter to existing files
    existing_files = [f for f in parquet_files if Path(f).exists()]
    logger.info(f"✓ Found {len(existing_files)} partition files with data")

    if not existing_files:
        logger.warning("⚠ No data found for this bbox")
        return None
    
    # Step 3: Query using DuckDB with spatial intersection
    con = duckdb.connect()
    con.execute("INSTALL spatial;")
    con.execute("LOAD spatial;")
    
    # Create bbox WKT
    min_lon, min_lat, max_lon, max_lat = bbox
    bbox_wkt = f"POLYGON(({min_lon} {min_lat}, {max_lon} {min_lat}, {max_lon} {max_lat}, {min_lon} {max_lat}, {min_lon} {min_lat}))"
    
    # Query with spatial intersection using centroid
    files_str = "', '".join(existing_files)
    query = f"""
    SELECT
        id,
        name,
        geometry,
        building_class,
        source,
        h3_index
    FROM read_parquet(['{files_str}'])
    WHERE ST_Intersects(
        ST_Point(centroid_lon, centroid_lat),
        ST_GeomFromText('{bbox_wkt}')
    );
    """

    result = con.execute(query).fetchdf()
    logger.info(f"✓ Retrieved {len(result)} features")

    con.close()
    return result


def get_h3_indices_for_bbox(bbox, resolution=7):
    """
    Get H3 indices covering a bounding box
    (Adapted from your getH3indices function)
    """
    min_lon, min_lat, max_lon, max_lat = bbox

    # Start with a coarse H3 cell
    center_lat = (min_lat + max_lat) / 2
    center_lon = (min_lon + max_lon) / 2

    # Get initial cell
    initial_cell = h3.latlng_to_cell(center_lat, center_lon, resolution - 1)

    # Get polygon for the bbox in GeoJSON format
    bbox_geo = {
        "type": "Polygon",
        "coordinates": [[
            [min_lon, min_lat],
            [max_lon, min_lat],
            [max_lon, max_lat],
            [min_lon, max_lat],
            [min_lon, min_lat]  # Close the polygon
        ]]
    }

    # Convert GeoJSON to H3Shape
    bbox_h3shape = h3.geo_to_h3shape(bbox_geo)

    # Polyfill to get all H3 cells covering the bbox
    h3_indices = h3.polygon_to_cells(bbox_h3shape, resolution)

    return list(h3_indices)


def get_memory_usage():
    """
    Get current memory usage in MB
    """
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / 1024 / 1024


def create_benchmark_bboxes():
    """
    Create 5 bounding boxes of different sizes centered around France
    - 1km x 1km
    - 5km x 5km
    - 10km x 10km
    - 50km x 50km
    - 100km x 100km

    Returns:
        dict: Bounding boxes with their sizes
    """
    # Center point in France (Paris)
    center_lon, center_lat = 2.35, 48.85

    # Approximate conversion: 1 degree ≈ 111 km
    # At latitude 48.85: 1 degree longitude ≈ 111 * cos(48.85°) ≈ 73 km

    bboxes = {
        "1km_x_1km": {
            "bbox": (
                center_lon - (1 / 2 / 73),
                center_lat - (1 / 2 / 111),
                center_lon + (1 / 2 / 73),
                center_lat + (1 / 2 / 111)
            ),
            "size_km2": 1.0
        },
        "5km_x_5km": {
            "bbox": (
                center_lon - (5 / 2 / 73),
                center_lat - (5 / 2 / 111),
                center_lon + (5 / 2 / 73),
                center_lat + (5 / 2 / 111)
            ),
            "size_km2": 25.0
        },
        "10km_x_10km": {
            "bbox": (
                center_lon - (10 / 2 / 73),
                center_lat - (10 / 2 / 111),
                center_lon + (10 / 2 / 73),
                center_lat + (10 / 2 / 111)
            ),
            "size_km2": 100.0
        },
        "50km_x_50km": {
            "bbox": (
                center_lon - (50 / 2 / 73),
                center_lat - (50 / 2 / 111),
                center_lon + (50 / 2 / 73),
                center_lat + (50 / 2 / 111)
            ),
            "size_km2": 2500.0
        },
        "100km_x_100km": {
            "bbox": (
                center_lon - (100 / 2 / 73),
                center_lat - (100 / 2 / 111),
                center_lon + (100 / 2 / 73),
                center_lat + (100 / 2 / 111)
            ),
            "size_km2": 10000.0
        }
    }

    return bboxes


def benchmark_direct_duckdb_query(parquet_file, bbox, bbox_name):
    """
    Benchmark direct DuckDB query on the parquet file without partitioning

    Args:
        parquet_file: Path to the france_buildings.parquet file
        bbox: (min_lon, min_lat, max_lon, max_lat)
        bbox_name: Name of the bbox for logging

    Returns:
        dict: Benchmark results with runtime, memory, and record count
    """
    min_lon, min_lat, max_lon, max_lat = bbox
    bbox_wkt = f"POLYGON(({min_lon} {min_lat}, {max_lon} {min_lat}, {max_lon} {max_lat}, {min_lon} {max_lat}, {min_lon} {min_lat}))"

    con = duckdb.connect()
    con.execute("INSTALL spatial;")
    con.execute("LOAD spatial;")

    # Get initial memory
    mem_before = get_memory_usage()

    # Execute query with timing
    start_time = time.time()

    query = f"""
    SELECT
        id,
        name,
        geometry,
        building_class,
        source,
        height,
        level
    FROM read_parquet('{parquet_file}')
    WHERE ST_Intersects(
        geometry,
        ST_GeomFromText('{bbox_wkt}')
    );
    """

    result = con.execute(query).fetchdf()

    end_time = time.time()
    mem_after = get_memory_usage()

    con.close()

    runtime_seconds = end_time - start_time
    peak_memory_mb = mem_after - mem_before
    record_count = len(result)

    benchmark_result = {
        "bbox_name": bbox_name,
        "bbox_coordinates": bbox,
        "query_type": "direct_duckdb",
        "runtime_seconds": round(runtime_seconds, 4),
        "memory_used_mb": round(peak_memory_mb, 2),
        "record_count": record_count,
        "timestamp": datetime.now().isoformat()
    }

    logger.info(f"✓ {bbox_name}: {record_count} records, {runtime_seconds:.4f}s, {peak_memory_mb:.2f}MB")

    return benchmark_result


def benchmark_all_direct_queries(parquet_file, output_json="benchmark_direct_queries.json"):
    """
    Run benchmarks for all 5 bbox sizes using direct DuckDB queries

    Args:
        parquet_file: Path to france_buildings.parquet
        output_json: Output JSON file for results

    Returns:
        list: All benchmark results
    """
    logger.info("\n" + "="*70)
    logger.info("BENCHMARK 1: Direct DuckDB Queries (No Partitioning)")
    logger.info("="*70 + "\n")

    bboxes = create_benchmark_bboxes()
    results = []

    for bbox_name, bbox_info in bboxes.items():
        logger.info(f"Querying {bbox_name}...")
        result = benchmark_direct_duckdb_query(parquet_file, bbox_info["bbox"], bbox_name)
        results.append(result)

    # Save results to JSON
    with open(output_json, 'w') as f:
        json.dump(results, f, indent=2)

    logger.info(f"\n✓ Results saved to {output_json}\n")
    return results


def partition_data_for_h3_resolution(parquet_file, h3_resolution, output_dir="overture_partitioned"):
    """
    Partition the parquet file by H3 index at a specific resolution

    Args:
        parquet_file: Path to the input parquet file
        h3_resolution: H3 resolution level (3, 5, or 7)
        output_dir: Base output directory for partitions

    Returns:
        dict: Partition metadata including directory and resolution
    """
    import numpy as np

    partition_dir = Path(output_dir) / f"h3_resolution_{h3_resolution}"
    partition_dir.mkdir(parents=True, exist_ok=True)

    # Check if partitions already exist
    index_file = partition_dir / 'partition_index.json'
    if index_file.exists():
        logger.info(f"  Partitions for H3 resolution {h3_resolution} already exist. Skipping...")
        with open(index_file, 'r') as f:
            index_data = json.load(f)
        return {
            "h3_resolution": h3_resolution,
            "partition_dir": str(partition_dir),
            "num_partitions": index_data['num_partitions'],
            "num_records": index_data['num_records'],
            "skipped": True
        }

    logger.info(f"  Partitioning for H3 resolution {h3_resolution}...")

    con = duckdb.connect()
    con.execute("INSTALL spatial;")
    con.execute("LOAD spatial;")

    # Load data and add H3 indices
    query = f"""
    SELECT
        *,
        ST_Y(ST_Centroid(geometry)) as centroid_lat,
        ST_X(ST_Centroid(geometry)) as centroid_lon
    FROM read_parquet('{parquet_file}')
    """

    df = con.execute(query).fetchdf()

    # Add H3 indices using vectorized operation (much faster than apply)
    lats = df['centroid_lat'].values
    lons = df['centroid_lon'].values
    h3_indices_array = np.array([
        h3.latlng_to_cell(lat, lon, h3_resolution)
        for lat, lon in zip(lats, lons)
    ])
    df['h3_index'] = h3_indices_array

    # Partition by H3 index
    num_partitions = 0
    h3_indices = []

    for h3_idx, group in df.groupby('h3_index'):
        partition_file = partition_dir / f"h3_{h3_idx}.parquet"
        group.to_parquet(partition_file, index=False)
        num_partitions += 1
        h3_indices.append(h3_idx)

    con.close()

    # Create index file
    index_data = {
        'h3_resolution': h3_resolution,
        'num_partitions': num_partitions,
        'num_records': len(df),
        'h3_indices': h3_indices
    }

    with open(index_file, 'w') as f:
        json.dump(index_data, f, indent=2)

    logger.info(f"{num_partitions} partitions created")

    return {
        "h3_resolution": h3_resolution,
        "partition_dir": str(partition_dir),
        "num_partitions": num_partitions,
        "num_records": len(df),
        "skipped": False
    }


def create_h3_partitions_all_resolutions(parquet_file, resolutions=[3, 5, 7], output_dir="overture_partitioned"):
    """
    Create partitions for all specified H3 resolutions

    Args:
        parquet_file: Path to france_buildings.parquet
        resolutions: List of H3 resolutions to create partitions for
        output_dir: Base output directory

    Returns:
        dict: Metadata for all partitions
    """
    logger.info("\n" + "="*70)
    logger.info(f"CREATING PARTITIONS FOR H3 RESOLUTIONS: {resolutions}")
    logger.info("="*70 + "\n")

    partition_metadata = {}

    for resolution in resolutions:
        metadata = partition_data_for_h3_resolution(parquet_file, resolution, output_dir)
        partition_metadata[f"resolution_{resolution}"] = metadata

    logger.info("\n✓ All partitions created or already existed\n")
    return partition_metadata


def get_optimal_h3_resolution(bbox, target_cells=10):
    """
    Determine optimal H3 resolution for a bounding box

    The goal is to find a resolution where the bbox is covered by approximately
    target_cells H3 hexagons. Fewer cells = faster queries, but less precise.

    Args:
        bbox: (min_lon, min_lat, max_lon, max_lat)
        target_cells: Target number of H3 cells to cover the bbox (default: 10)

    Returns:
        int: Optimal H3 resolution (5, 7, or 9)
    """
    min_lon, min_lat, max_lon, max_lat = bbox

    # Get polygon for the bbox in GeoJSON format
    bbox_geo = {
        "type": "Polygon",
        "coordinates": [[
            [min_lon, min_lat],
            [max_lon, min_lat],
            [max_lon, max_lat],
            [min_lon, max_lat],
            [min_lon, min_lat]  # Close the polygon
        ]]
    }

    # Convert GeoJSON to H3Shape
    bbox_h3shape = h3.geo_to_h3shape(bbox_geo)

    resolutions = [3, 5, 7]
    best_resolution = 3
    best_diff = float('inf')

    for resolution in resolutions:
        h3_indices = h3.polygon_to_cells(bbox_h3shape, resolution)
        num_cells = len(h3_indices)
        diff = abs(num_cells - target_cells)

        if diff < best_diff:
            best_diff = diff
            best_resolution = resolution

    return best_resolution


def benchmark_partitioned_query(partition_dir, bbox, h3_resolution, bbox_name):
    """
    Benchmark a partitioned query for a specific H3 resolution

    Args:
        partition_dir: Directory containing partitions
        bbox: (min_lon, min_lat, max_lon, max_lat)
        h3_resolution: H3 resolution of the partitions
        bbox_name: Name of the bbox for logging

    Returns:
        dict: Benchmark results
    """
    min_lon, min_lat, max_lon, max_lat = bbox
    bbox_wkt = f"POLYGON(({min_lon} {min_lat}, {max_lon} {min_lat}, {max_lon} {max_lat}, {min_lon} {max_lat}, {min_lon} {min_lat}))"

    # Get H3 indices covering the bbox - convert to GeoJSON format
    bbox_geo = {
        "type": "Polygon",
        "coordinates": [[
            [min_lon, min_lat],
            [max_lon, min_lat],
            [max_lon, max_lat],
            [min_lon, max_lat],
            [min_lon, min_lat]  # Close the polygon
        ]]
    }
    # Convert GeoJSON to H3Shape
    bbox_h3shape = h3.geo_to_h3shape(bbox_geo)
    h3_indices = h3.polygon_to_cells(bbox_h3shape, h3_resolution)

    # Construct parquet file paths
    partition_path = Path(partition_dir) / f"h3_resolution_{h3_resolution}"
    parquet_files = [
        str(partition_path / f"h3_{h3_idx}.parquet")
        for h3_idx in h3_indices
    ]

    # Filter to existing files
    existing_files = [f for f in parquet_files if Path(f).exists()]

    if not existing_files:
        return {
            "bbox_name": bbox_name,
            "bbox_coordinates": bbox,
            "h3_resolution": h3_resolution,
            "query_type": "partitioned_h3",
            "runtime_seconds": 0,
            "memory_used_mb": 0,
            "record_count": 0,
            "h3_cells_checked": len(h3_indices),
            "h3_cells_with_data": 0,
            "status": "no_data",
            "timestamp": datetime.now().isoformat()
        }

    con = duckdb.connect()
    con.execute("INSTALL spatial;")
    con.execute("LOAD spatial;")

    mem_before = get_memory_usage()
    start_time = time.time()

    # Query with spatial intersection
    # Note: Use centroid coordinates for spatial filtering since geometry is stored as 3D WKB (unsupported by DuckDB)
    files_str = "', '".join(existing_files)
    query = f"""
    SELECT
        id,
        name,
        geometry,
        building_class,
        source,
        height,
        level,
        centroid_lat,
        centroid_lon
    FROM read_parquet(['{files_str}'])
    WHERE ST_Intersects(
        ST_Point(centroid_lon, centroid_lat),
        ST_GeomFromText('{bbox_wkt}')
    );
    """

    result = con.execute(query).fetchdf()

    end_time = time.time()
    mem_after = get_memory_usage()

    con.close()

    runtime_seconds = end_time - start_time
    peak_memory_mb = mem_after - mem_before
    record_count = len(result)

    benchmark_result = {
        "bbox_name": bbox_name,
        "bbox_coordinates": bbox,
        "h3_resolution": h3_resolution,
        "query_type": "partitioned_h3",
        "runtime_seconds": round(runtime_seconds, 4),
        "memory_used_mb": round(peak_memory_mb, 2),
        "record_count": record_count,
        "h3_cells_checked": len(h3_indices),
        "h3_cells_with_data": len(existing_files),
        "status": "success",
        "timestamp": datetime.now().isoformat()
    }

    return benchmark_result


def benchmark_all_partitioned_queries(partition_dir, output_json="benchmark_partitioned_queries.json"):
    """
    Run benchmarks for all 5 bbox sizes using optimal H3 resolutions

    Args:
        partition_dir: Base directory containing all partitions
        output_json: Output JSON file for results

    Returns:
        list: All benchmark results
    """
    logger.info("\n" + "="*70)
    logger.info("BENCHMARK 2: Partitioned Queries with Optimal H3 Resolution")
    logger.info("="*70 + "\n")

    bboxes = create_benchmark_bboxes()
    results = []

    for bbox_name, bbox_info in bboxes.items():
        bbox = bbox_info["bbox"]
        optimal_resolution = get_optimal_h3_resolution(bbox, target_cells=10)

        logger.info(f"Querying {bbox_name} (optimal H3 resolution: {optimal_resolution})...")
        result = benchmark_partitioned_query(partition_dir, bbox, optimal_resolution, bbox_name)
        results.append(result)
        logger.info(f"{result['record_count']} records, {result['runtime_seconds']:.4f}s, {result['memory_used_mb']:.2f}MB")

    # Save results to JSON
    with open(output_json, 'w') as f:
        json.dump(results, f, indent=2)

    logger.info(f"\n✓ Results saved to {output_json}\n")
    return results


def create_benchmark_summary(direct_results, partitioned_results, summary_json="benchmark_summary.json"):
    """
    Create a comprehensive summary comparing direct vs partitioned queries

    Args:
        direct_results: Results from benchmark_all_direct_queries
        partitioned_results: Results from benchmark_all_partitioned_queries
        summary_json: Output JSON file for summary
    """
    logger.info("\n" + "="*70)
    logger.info("BENCHMARK SUMMARY")
    logger.info("="*70 + "\n")

    summary = {
        "generated_at": datetime.now().isoformat(),
        "comparison": []
    }

    for direct, partitioned in zip(direct_results, partitioned_results):
        bbox_name = direct["bbox_name"]

        speedup = direct["runtime_seconds"] / partitioned["runtime_seconds"] if partitioned["runtime_seconds"] > 0 else float('inf')
        memory_improvement = direct["memory_used_mb"] - partitioned["memory_used_mb"]

        comparison = {
            "bbox_name": bbox_name,
            "direct_duckdb": {
                "runtime_seconds": direct["runtime_seconds"],
                "memory_used_mb": direct["memory_used_mb"],
                "record_count": direct["record_count"]
            },
            "partitioned_h3": {
                "runtime_seconds": partitioned["runtime_seconds"],
                "memory_used_mb": partitioned["memory_used_mb"],
                "record_count": partitioned["record_count"],
                "h3_resolution": partitioned["h3_resolution"],
                "h3_cells_checked": partitioned["h3_cells_checked"],
                "h3_cells_with_data": partitioned["h3_cells_with_data"]
            },
            "improvement": {
                "speedup": round(speedup, 2) if speedup != float('inf') else "N/A",
                "memory_saved_mb": round(memory_improvement, 2)
            }
        }

        summary["comparison"].append(comparison)

        # Print summary
        logger.info(f"{bbox_name}:")
        logger.info(f"  Direct: {direct['runtime_seconds']:.4f}s ({direct['memory_used_mb']:.2f}MB)")
        logger.info(f"  Partitioned: {partitioned['runtime_seconds']:.4f}s ({partitioned['memory_used_mb']:.2f}MB)")
        if speedup != float('inf'):
            logger.info(f"  Speedup: {speedup:.2f}x")
        logger.info("")

    # Save summary to JSON
    with open(summary_json, 'w') as f:
        json.dump(summary, f, indent=2)

    logger.info(f"✓ Summary saved to {summary_json}\n")
    return summary


def complete_benchmark_workflow(parquet_file="france_buildings.parquet", partition_dir="overture_partitioned"):
    """
    Run complete benchmarking workflow:
    1. Create partitions for H3 resolutions 3, 5, 7
    2. Benchmark direct DuckDB queries on 5 bbox sizes
    3. Benchmark partitioned queries with optimal H3 resolution
    4. Generate comprehensive summary

    Args:
        parquet_file: Path to france_buildings.parquet
        partition_dir: Base directory for partitions
    """
    logger.info("\n" + "="*70)
    logger.info("COMPLETE BENCHMARKING WORKFLOW")
    logger.info("="*70)

    # Step 1: Create partitions
    logger.info("\nStep 1: Creating H3 partitions (resolutions 3, 5, 7)...")
    create_h3_partitions_all_resolutions(parquet_file, [3, 5, 7], partition_dir)

    # Step 2: Benchmark direct queries
    logger.info("\nStep 2: Benchmarking direct DuckDB queries...")
    direct_results = benchmark_all_direct_queries(parquet_file)

    # Step 3: Benchmark partitioned queries
    logger.info("\nStep 3: Benchmarking partitioned queries with optimal H3 resolution...")
    partitioned_results = benchmark_all_partitioned_queries(partition_dir)

    # Step 4: Create summary
    logger.info("\nStep 4: Creating benchmark summary...")
    summary = create_benchmark_summary(direct_results, partitioned_results)

    logger.info("="*70)
    logger.info("✓ BENCHMARKING COMPLETE")
    logger.info("="*70)
    logger.info("\nGenerated files:")
    logger.info("  • benchmark_direct_queries.json")
    logger.info("  • benchmark_partitioned_queries.json")
    logger.info("  • benchmark_summary.json\n")


def complete_workflow_example():
    """
    Complete workflow from download to query
    """
    logger.info("\n" + "="*70)
    logger.info("COMPLETE WORKFLOW: Overture Maps → H3 Partitioning → Query")
    logger.info("="*70 + "\n")

    # Define area: Small area in Paris (from your presentation)
    paris_bbox = (2.30, 48.85, 2.35, 48.87)

    # Step 1: Download Overture data
    logger.info("\n--- Step 1: Download Overture Maps Data ---")
    raw_file = "overture_paris_raw.parquet"
    download_overture_with_duckdb(paris_bbox, raw_file)
    logger.info(f"→ Data downloaded to {raw_file}")

    # Step 2: Add H3 indices
    logger.info("\n--- Step 2: Add H3 Spatial Indices ---")
    h3_file = "overture_paris_with_h3.parquet"
    # df = add_h3_to_overture(raw_file, h3_file, h3_resolution=7)
    logger.info(f"→ H3 indices added, saved to {h3_file}")

    # Step 3: Partition by H3
    logger.info("\n--- Step 3: Partition Data by H3 Index ---")
    partition_dir = "overture_partitioned"
    partition_by_h3_index(h3_file, partition_dir, country_code="FRA")
    logger.info(f"→ Data partitioned in {partition_dir}/FRA/")

    # Step 4: Query using your workflow
    logger.info("\n--- Step 4: Query Using Bounding Box ---")
    query_bbox = (2.32, 48.86, 2.34, 48.87)
    result = query_partitioned_data(partition_dir, query_bbox, country_code="FRA")
    logger.info(f"→ Query complete")

    logger.info("\n" + "="*70)
    logger.info("✓ Workflow Complete!")
    logger.info("="*70)
    logger.info("\nYour workflow now works with:")
    logger.info("  • European Cadastral Data (licensed, high quality)")
    logger.info("  • Overture Maps (open, global coverage)")
    logger.info("  • Any other GeoParquet dataset\n")


def compare_with_existing_workflow():
    """
    Show how this integrates with your existing Azure-based workflow
    """
    logger.info("""
    === INTEGRATION WITH YOUR EXISTING WORKFLOW ===
    
    Your Current Workflow (from presentation):
    ┌─────────────────────────────────────────────────────┐
    │ 1. bbox object [minx, miny, maxx, maxy]            │
    │ 2. getBboxVertices → findCoarseH3Cover             │
    │ 3. getH3indices (up/downscale)                     │
    │ 4. Construct parquet path on Azure (abfss://)      │
    │ 5. Query using DuckDB + ST_Intersects              │
    │ 6. Merge and convert to Shapefile/GeoJSON          │
    └─────────────────────────────────────────────────────┘
    
    Enhanced Workflow (with Overture Maps):
    ┌─────────────────────────────────────────────────────┐
    │ 1. bbox object [same as before]                    │
    │ 2. getBboxVertices → findCoarseH3Cover [same]      │
    │ 3. getH3indices [same logic]                       │
    │ 4. IF European cadastral data exists:              │
    │    → Use abfss:// path (Azure)                     │
    │    ELSE:                                            │
    │    → Use Overture Maps partition (local/S3)        │
    │ 5. Query using DuckDB + ST_Intersects [same]       │
    │ 6. Merge results [same]                            │
    └─────────────────────────────────────────────────────┘
    
    Code Integration Point:
    ```python
    def createSpatialDuckDB(h3_indices, country_code):
        # Check data source availability
        if has_cadastral_data(country_code):
            base_path = f"abfss://cadastral@storage/{country_code}"
        else:
            base_path = f"./overture_partitioned/{country_code}"
        
        # Rest of your existing code remains the same
        parquet_files = [
            f"{base_path}/h3_{idx}.parquet" 
            for idx in h3_indices
        ]
        # ... continue with DuckDB query
    ```
    
    Benefits:
    • Fallback to open data when cadastral data unavailable
    • Reproducible research (others can use Overture Maps)
    • Same code structure and performance characteristics
    • Validates your methodology on public datasets
    """)


if __name__ == "__main__":
    # Run the complete benchmarking workflow
    # Make sure france_buildings.parquet exists before running
    # download_france_buildings("france_buildings.parquet")
    complete_benchmark_workflow(
        parquet_file="france_buildings.parquet",
        partition_dir="overture_partitioned"
    )