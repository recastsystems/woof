//! A CIN, LFC or EL map with nothing to draw says why, instead of a general note that reads like a
//! failed render. On a cold day no parcel reaches an LFC, CIN and the LFC are missing everywhere, and every CIN map is
//! empty. The note is a row of the product table (`WeatherProduct::empty_note`).

use rustwx_render::{
    ColormapBuildOptions, EmptyNote, Field2D, GridShape, LatLonGrid, MapRenderRequest, ProductKey, ProjectedDomain,
    ProjectedExtent, WeatherProduct, build_colormap, render_image,
};

const NO_LFC: &str = "No lifted air becomes buoyant here (no level of free convection)";

fn request(product: WeatherProduct, value: f32) -> MapRenderRequest {
    let shape = GridShape::new(60, 40).expect("grid shape");
    let mut lat = Vec::with_capacity(shape.len());
    let mut lon = Vec::with_capacity(shape.len());
    for j in 0..shape.ny {
        for i in 0..shape.nx {
            lat.push(38.0 + 6.0 * j as f32 / (shape.ny - 1) as f32);
            lon.push(-100.0 + 10.0 * i as f32 / (shape.nx - 1) as f32);
        }
    }
    let grid = LatLonGrid::new(shape, lat, lon).expect("grid");
    let field = Field2D::new(ProductKey::named(product.slug()), "J/kg", grid, vec![value; shape.len()])
        .expect("field");
    let mut request = MapRenderRequest::for_weather_product(field, product);
    request.projected_domain = Some(ProjectedDomain {
        x: (0..shape.ny).flat_map(|_| (0..shape.nx).map(|i| i as f64)).collect(),
        y: (0..shape.ny).flat_map(|j| std::iter::repeat_n(j as f64, shape.nx)).collect(),
        extent: ProjectedExtent {
            x_min: 0.0,
            x_max: (shape.nx - 1) as f64,
            y_min: 0.0,
            y_max: (shape.ny - 1) as f64,
        },
    });
    request
}

#[test]
fn an_all_missing_cin_map_says_no_parcel_reaches_its_lfc() {
    for product in [WeatherProduct::Sbcin, WeatherProduct::Mlcin, WeatherProduct::Mucin, WeatherProduct::Lfc] {
        assert_eq!(request(product, f32::NAN).empty_note, Some(EmptyNote::Missing(NO_LFC.into())), "{product:?}");
    }
    assert_eq!(
        request(WeatherProduct::El, f32::NAN).empty_note,
        Some(EmptyNote::Always("No equilibrium level reaches 4 km here".into()))
    );
    // Products whose empty map has other reasons keep the generic note.
    assert_eq!(request(WeatherProduct::Sbcape, f32::NAN).empty_note, None);
    assert_eq!(request(WeatherProduct::Sbecin, f32::NAN).empty_note, None);

    // The note is drawn: the all-missing SBCIN map differs from the same map with the generic note.
    let noted = request(WeatherProduct::Sbcin, f32::NAN);
    let mut generic = noted.clone();
    generic.empty_note = None;
    let noted_image = render_image(&noted).expect("render the noted map");
    let generic_image = render_image(&generic).expect("render the generic map");
    assert_ne!(noted_image.as_raw(), generic_image.as_raw(), "the CIN note must replace the generic one");
    if let Some(dir) = std::env::var_os("RW_EMPTY_NOTE_PNG_DIR") {
        let dir = std::path::PathBuf::from(dir);
        std::fs::create_dir_all(&dir).expect("png dir");
        noted_image.save(dir.join("sbcin-all-missing.png")).expect("save the noted map");
        generic_image.save(dir.join("sbcin-all-missing-generic.png")).expect("save the generic map");
    }

    // A map with any parcel that reaches an LFC draws it, so it never carries the note.
    let drawn = request(WeatherProduct::Sbcin, 0.0);
    assert_ne!(render_image(&drawn).expect("render").as_raw(), noted_image.as_raw());
}

/// Why each note is true: every value CIN and the LFC take has a colour, so their maps are empty only where every
/// parcel lacks an LFC; the EL scale starts at 4 km.
#[test]
fn the_notes_match_the_scales() {
    let visible = |product: WeatherProduct, value: f64| {
        let request = request(product, f32::NAN);
        let options = ColormapBuildOptions { render_density: request.render_density, legend: request.legend };
        build_colormap(&request.scale, options).map(value).a > 0
    };
    for product in [WeatherProduct::Sbcin, WeatherProduct::Mlcin, WeatherProduct::Mucin] {
        for cin in [0.0, -0.4, -24.0, -150.0, -300.0, -1500.0] {
            assert!(visible(product, cin), "{product:?}: CIN {cin} must have a colour");
        }
    }
    for lfc in [0.0, 10.0, 2500.0, 8000.0, 15000.0] {
        assert!(visible(WeatherProduct::Lfc, lfc), "LFC {lfc} m must have a colour");
    }
    for el in [4000.0, 9000.0, 20000.0] {
        assert!(visible(WeatherProduct::El, el), "EL {el} m must have a colour");
    }
    assert!(!visible(WeatherProduct::El, 3000.0), "the EL scale starts at 4 km");
}
