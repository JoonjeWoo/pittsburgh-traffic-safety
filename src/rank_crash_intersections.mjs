import fs from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import { parseCsv } from './crash_csv.mjs';

const root = fileURLToPath(new URL('../', import.meta.url));
const years = [2020, 2021, 2022];
const radius = 15;
const topCount = 15;
const neighborhoods = JSON.parse(await fs.readFile(root + 'outputs/reference/neighborhoods.geojson', 'utf8')).features;
const signals = JSON.parse(await fs.readFile(root + 'outputs/reference/signalized_intersections.geojson', 'utf8')).features;
const sources = years.map(y => `data/WRPDC_${y}_Crash_Data.csv`);
const all = (await Promise.all(sources.map(async f => parseCsv(await fs.readFile(root + f, 'utf8'))))).flat();
const city = all.filter(r => Number(r.MUNICIPALITY) === 2301 && r.INTERSECTION === '1');
if (new Set(city.map(r => r.CRASH_CRN)).size !== city.length) throw new Error('Duplicate crash IDs');
const valid = city.filter(r => r.DEC_LAT.trim() && r.DEC_LONG.trim() &&
  Number.isFinite(+r.DEC_LAT) && Number.isFinite(+r.DEC_LONG) &&
  Math.abs(+r.DEC_LAT) <= 90 && Math.abs(+r.DEC_LONG) <= 180 && (+r.DEC_LAT || +r.DEC_LONG))
  .map(r => ({ ...r, point: [+r.DEC_LONG, +r.DEC_LAT] }));

function distance(a, b) {
  const radians = Math.PI / 180;
  const dlat = (b[1] - a[1]) * radians, dlon = (b[0] - a[0]) * radians;
  const h = Math.sin(dlat / 2) ** 2 + Math.cos(a[1] * radians) * Math.cos(b[1] * radians) * Math.sin(dlon / 2) ** 2;
  return 6371008.8 * 2 * Math.asin(Math.min(1, Math.sqrt(h)));
}
function inRing(p, ring) {
  let inside = false;
  for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
    const a = ring[i], b = ring[j];
    if ((a[1] > p[1]) !== (b[1] > p[1]) && p[0] < (b[0] - a[0]) * (p[1] - a[1]) / (b[1] - a[1]) + a[0]) inside = !inside;
  }
  return inside;
}
function neighborhood(p) {
  return neighborhoods.find(f => {
    const polygons = f.geometry.type === 'Polygon' ? [f.geometry.coordinates] : f.geometry.coordinates;
    return polygons.some(rings => inRing(p, rings[0]) && !rings.slice(1).some(ring => inRing(p, ring)));
  })?.properties.hood ?? 'Outside mapped neighborhoods';
}
const targetNames = new Set(['Central Business District', 'Strip District', 'Lower Lawrenceville', 'Central Lawrenceville', 'Upper Lawrenceville']);
function groupCrashes(tolerance) {
  const groups = signals.map(s => ({ id: String(s.id), name: s.properties.description,
    point: s.geometry.coordinates.slice(0, 2), method: 'Nearest city signal location', records: [] }));
  const remaining = [];
  for (const r of valid) {
    let nearest, best = Infinity;
    for (const g of groups) {
      const d = distance(r.point, g.point);
      if (d < best) { nearest = g; best = d; }
    }
    if (best <= tolerance) nearest.records.push(r); else remaining.push(r);
  }
  // Unmatched locations remain eligible, so the ranking is not restricted to signals.
  // Start at the most common remaining coordinate; never grow a chain along a street.
  const exact = new Map();
  for (const r of remaining) {
    const key = r.point.join(',');
    if (!exact.has(key)) exact.set(key, { point: r.point, records: [] });
    exact.get(key).records.push(r);
  }
  const seeds = [...exact.values()].sort((a, b) => b.records.length - a.records.length || a.point[1] - b.point[1] || a.point[0] - b.point[0]);
  const unassigned = new Set(remaining);
  for (const seed of seeds) {
    if (!seed.records.some(r => unassigned.has(r))) continue;
    const records = [...unassigned].filter(r => distance(seed.point, r.point) <= tolerance);
    records.forEach(r => unassigned.delete(r));
    groups.push({ id: `cluster:${seed.point.join(',')}`, name: '', point: seed.point,
      method: 'Crash coordinate cluster (unverified intersection)', records });
  }
  const seen = new Set();
  for (const g of groups) for (const r of g.records) {
    if (seen.has(r.CRASH_CRN) || distance(r.point, g.point) > tolerance + 1e-6) throw new Error('Invalid crash assignment');
    seen.add(r.CRASH_CRN);
  }
  if (seen.size !== valid.length) throw new Error('Unaccounted crash');
  return groups.filter(g => g.records.length > 1).map(g => {
    const records = g.records;
    const streets = [...new Set(records.map(r => r.STREET_NAME.trim()).filter(Boolean))].sort().join('; ');
    const row = {
      intersection_id: g.id, intersection: g.name || streets, neighborhood: neighborhood(g.point),
      match_method: g.method, latitude: g.point[1], longitude: g.point[0], crash_count: records.length,
      injury_or_fatal_crashes: records.filter(r => r.INJURY_OR_FATAL === '1').length,
      fatal_or_serious_injury_crashes: records.filter(r => r.FATAL_OR_MAJ_INJ === '1').length,
      fatalities: records.reduce((s, r) => s + Number(r.FATAL_COUNT), 0),
      injured_people: records.reduce((s, r) => s + Number(r.INJURY_COUNT), 0),
      missing_injury_count: records.filter(r => !r.INJURY_COUNT.trim()).length,
      ...Object.fromEntries(years.map(y => [`crashes_${y}`, records.filter(r => +r.CRASH_YEAR === y).length])),
      max_distance_m: +Math.max(...records.map(r => distance(r.point, g.point))).toFixed(2),
      reported_street_names: streets,
      crash_ids: records.map(r => r.CRASH_CRN).sort().join('; '),
      map_url: `https://www.google.com/maps?q=${g.point[1]},${g.point[0]}`,
    };
    if (years.reduce((s, y) => s + row[`crashes_${y}`], 0) !== row.crash_count) throw new Error('Year reconciliation failed');
    return row;
  }).sort((a, b) => b.crash_count - a.crash_count || b.injury_or_fatal_crashes - a.injury_or_fatal_crashes ||
    b.fatal_or_serious_injury_crashes - a.fatal_or_serious_injury_crashes || a.intersection_id.localeCompare(b.intersection_id));
}
const results = groupCrashes(radius);
const target = results.filter(r => targetNames.has(r.neighborhood));
async function csv(filename, rows) {
  const headers = Object.keys(rows[0]);
  const quote = v => '"' + String(v).replaceAll('"', '""') + '"';
  await fs.writeFile(root + 'outputs/' + filename,
    [headers, ...rows.map(r => headers.map(h => r[h]))].map(r => r.map(quote).join(',')).join('\n') + '\n');
}
await csv(`pittsburgh_repeat_intersections_${radius}m.csv`, results);
await csv(`downtown_strip_lawrenceville_intersections_${radius}m.csv`, target);
await csv(`top_${topCount}_intersections_${radius}m.csv`, target.slice(0, topCount).map((row, index) => ({ rank: index + 1, ...row })));
const summary = {
  sources, radius_m: radius, city_intersection_crashes: city.length,
  valid_coordinates: valid.length, excluded_missing_or_invalid_coordinates: city.length - valid.length,
  city_repeat_locations: results.length, city_crashes_at_repeat_locations: results.reduce((s,r)=>s+r.crash_count,0),
  target_repeat_locations: target.length,
  method: `Each intersection-flagged Pittsburgh crash is assigned once to the nearest city signal point within ${radius} m. Unmatched crashes are grouped within ${radius} m of the most frequent remaining coordinate, without chain expansion. Keep groups with at least two crashes. Neighborhood is determined from the group anchor using official city polygons.`,
  ranking: 'Total crashes descending; ties broken by injury-or-fatal crashes, then fatal-or-serious-injury crashes, then stable ID. Top 15 overall across all requested neighborhoods, not 15 per neighborhood.',
  neighborhood_scope: [...targetNames],
  limitations: 'Spatial assignments are approximate. Nearby junctions may be confused, and crashes farther than the tolerance may split a physical intersection. Unmatched groups have reported roadway names, not verified cross-street pairs. Counts are crash burden, not traffic-volume-adjusted risk. Reference layers are snapshots downloaded for this analysis and may not reflect every 2020-2022 layout.',
  references: ['https://data.wprdc.org/dataset/neighborhoods2', 'https://data.wprdc.org/dataset/city-of-pittsburgh-signalized-intersections'],
};
await fs.writeFile(root + `outputs/intersections_${radius}m_methodology.json`, JSON.stringify(summary, null, 2));
console.log(JSON.stringify({ summary, top: target.slice(0, topCount).map(({intersection,neighborhood,crash_count,match_method,injury_or_fatal_crashes})=>({intersection,neighborhood,crash_count,match_method,injury_or_fatal_crashes})) }, null, 2));
