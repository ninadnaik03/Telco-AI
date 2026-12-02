import pytest

from scripts.fetch_mumbai_osm_buildings import parse_buildings


def test_osm_extractor_uses_closed_footprints_and_marks_height_provenance():
    xml = """<osm version="0.6">
      <node id="1" lat="18.9" lon="72.8"/><node id="2" lat="18.9" lon="72.801"/>
      <node id="3" lat="18.901" lon="72.801"/><node id="4" lat="18.901" lon="72.8"/>
      <way id="10"><nd ref="1"/><nd ref="2"/><nd ref="3"/><nd ref="4"/><nd ref="1"/>
        <tag k="building" v="commercial"/><tag k="building:levels" v="5"/></way>
      <way id="11"><nd ref="1"/><nd ref="2"/><tag k="building" v="yes"/></way>
    </osm>"""
    features = parse_buildings(xml)
    assert len(features) == 1
    props = features[0]["properties"]
    assert props["osm_way_id"] == "10"
    assert props["height_m"] == pytest.approx(15.0)
    assert props["height_provenance"] == "estimated_from_building_levels"
    assert features[0]["geometry"]["type"] == "Polygon"


def test_osm_extractor_rejects_invalid_xml_and_empty_assets():
    with pytest.raises(ValueError):
        parse_buildings("not xml")
    assert parse_buildings('<osm version="0.6"/>') == []


def test_tagged_feet_heights_are_converted_to_meters():
    xml = """<osm><node id="1" lat="1" lon="1"/><node id="2" lat="1" lon="2"/>
    <node id="3" lat="2" lon="2"/><way id="20"><nd ref="1"/><nd ref="2"/><nd ref="3"/><nd ref="1"/>
    <tag k="building" v="yes"/><tag k="height" v="30 ft"/></way></osm>"""
    feature = parse_buildings(xml)[0]
    assert feature["properties"]["height_m"] == pytest.approx(9.144)
    assert feature["properties"]["height_provenance"] == "osm_height_tag"
