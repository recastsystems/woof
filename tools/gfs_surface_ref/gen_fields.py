"""Write fields.inc (Fortran) from the GFS_SFC_FIELDS X-macro of gfs_surface.cu."""
import re, sys
def fields(cu_text):
    m = re.search(r"#define GFS_SFC_FIELDS\(X\)(.*?)\n\n", cu_text, re.S)
    return re.findall(r"X\((\w+)\)", m.group(1))
if __name__ == "__main__":
    names = fields(open(sys.argv[1]).read())
    with open(sys.argv[2], "w") as f:
        for k, name in enumerate(names, 1):
            f.write(f"integer, parameter :: F_{name} = {k}\n")
        f.write(f"integer, parameter :: GFS_SFC_NFIELDS = {len(names)}\n")
    print(len(names), "fields")
