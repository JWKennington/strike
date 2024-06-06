paths = {
	"datarootdir": "${prefix}/share".replace("${prefix}", "/usr"),
	"prefix": "/usr"
}
paths["pkgdatadir"] = paths["datarootdir"] + "/strike"