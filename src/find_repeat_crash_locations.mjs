// Run with: node src/find_repeat_crash_locations.mjs
// These are repeated reported coordinates, not a spatially joined intersection inventory.
import fs from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import path from 'node:path';

const root = fileURLToPath(new URL('../', import.meta.url));

function parseCsv(text) {
  const rows = [];
  let row = [], value = '', quoted = false;
  for (let i = 0; i < text.length; i++) {
    const char = text[i];
    if (char === '"') {
      if (quoted && text[i + 1] === '"') { value += '"'; i++; }
      else quoted = !quoted;
    } else if (char === ',' && !quoted) {
      row.push(value); value = '';
    } else if (char === '\n' && !quoted) {
      row.push(value.replace(/\r$/, '')); rows.push(row); row = []; value = '';
    } else value += char;
  }
  if (value || row.length) { row.push(value.replace(/\r$/, '')); rows.push(row); }
  if (quoted) throw new Error('Unclosed CSV quote');
  const headers = rows.shift();
  return rows.map(values => {
    if (values.length !== headers.length) throw new Error('CSV column count mismatch');
    return Object.fromEntries(headers.map((key, i) => [key, values[i]]));
  });
}

const years = [2020, 2021, 2022];
const sources = years.map(year => `data/WRPDC_${year}_Crash_Data.csv`);
const rows = (await Promise.all(sources.map(async source =>
  parseCsv(await fs.readFile(path.join(root, source), 'utf8'))))).flat();
const city = rows.filter(row => Number(row.MUNICIPALITY) === 2301);
const unique = new Map();
for (const row of city) {
  if (!row.CRASH_CRN) throw new Error('Missing crash ID');
  if (unique.has(row.CRASH_CRN)) throw new Error(`Duplicate crash ID: ${row.CRASH_CRN}`);
  unique.set(row.CRASH_CRN, row);
}
const intersections = [...unique.values()].filter(row => row.INTERSECTION === '1');
const groups = new Map();
let missingCoordinates = 0;
for (const row of intersections) {
  const lat = Number(row.DEC_LAT), lon = Number(row.DEC_LONG);
  if (!row.DEC_LAT.trim() || !row.DEC_LONG.trim() || !Number.isFinite(lat) ||
      !Number.isFinite(lon) || lat < -90 || lat > 90 || lon < -180 || lon > 180 ||
      (lat === 0 && lon === 0)) { missingCoordinates++; continue; }
  const key = `${lat},${lon}`;
  if (!groups.has(key)) groups.set(key, []);
  groups.get(key).push(row);
}
const results = [...groups.entries()].filter(([, records]) => records.length > 1)
  .map(([key, records]) => {
    const [latitude, longitude] = key.split(',').map(Number);
    return {
      latitude, longitude,
      reported_street_names: [...new Set(records.map(row => row.STREET_NAME.trim()).filter(Boolean))].sort().join('; '),
      crash_count: records.length,
      ...Object.fromEntries(years.map(year => [`crashes_${year}`, records.filter(row => Number(row.CRASH_YEAR) === year).length])),
      crash_ids: records.map(row => row.CRASH_CRN).sort().join('; '),
      map_url: `https://www.google.com/maps?q=${latitude},${longitude}`,
    };
  }).sort((a, b) => b.crash_count - a.crash_count || a.latitude - b.latitude || a.longitude - b.longitude);
const summary = {
  sources,
  municipality_code: '02301',
  municipality: 'Pittsburgh City',
  municipality_dictionary: 'https://data.wprdc.org/dataset/allegheny-county-crash-data/resource/fb81a55f-c560-4541-9ad4-7ea7c41f79e7',
  method: 'Filter MUNICIPALITY=02301 and INTERSECTION=1. Count unique CRASH_CRN at identical numeric DEC_LAT and DEC_LONG, without additional rounding. Keep counts greater than 1 across 2020-2022 combined.',
  limitations: 'Reported coordinate locations are not unique physical intersections. Different coordinates can split one intersection; rounded coordinates can merge nearby locations. STREET_NAME contains only the reported roadway, not necessarily both cross streets. A street network spatial join is required for a complete physical-intersection inventory.',
  source_rows: rows.length,
  city_crashes: city.length,
  intersection_crashes: intersections.length,
  excluded_missing_or_invalid_coordinates: missingCoordinates,
  repeated_coordinate_locations: results.length,
  crashes_at_repeated_locations: results.reduce((sum, row) => sum + row.crash_count, 0),
  singleton_locations: [...groups.values()].filter(records => records.length === 1).length,
};
if (summary.crashes_at_repeated_locations + summary.singleton_locations + missingCoordinates !== intersections.length)
  throw new Error('Crash counts do not reconcile');
for (const row of results) {
  if (years.reduce((sum, year) => sum + row[`crashes_${year}`], 0) !== row.crash_count)
    throw new Error('Annual counts do not reconcile');
}
const out = path.join(root, 'outputs');
await fs.mkdir(out, { recursive: true });
const headers = ['latitude', 'longitude', 'reported_street_names', 'crash_count', ...years.map(year => `crashes_${year}`), 'crash_ids', 'map_url'];
const escape = value => '"' + String(value).replaceAll('"', '""') + '"';
await fs.writeFile(path.join(out, 'pittsburgh_repeat_intersection_locations.csv'),
  [headers, ...results.map(row => headers.map(header => row[header]))].map(row => row.map(escape).join(',')).join('\n') + '\n');
await fs.writeFile(path.join(out, 'pittsburgh_repeat_intersection_methodology.json'), JSON.stringify(summary, null, 2) + '\n');
console.log(JSON.stringify({ ...summary, top_10: results.slice(0, 10) }, null, 2));
