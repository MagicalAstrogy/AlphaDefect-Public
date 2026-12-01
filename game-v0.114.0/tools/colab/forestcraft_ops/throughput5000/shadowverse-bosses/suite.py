import sys
from package_course import package,here,prior,read,record
role=sys.argv[1]
assert role in ("g4","tpu")
k=4 if role=="g4" else 2
package.suite(role,work=here,write=record,expected=read(prior/(role+"-suite.json"))["passed"]+k)
