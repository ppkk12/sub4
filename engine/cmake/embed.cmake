# cmake -DIN=file -DOUT=header -DSYM=name -P embed.cmake : `const unsigned char SYM[]` with the file's bytes
file(READ ${IN} hex HEX)
string(REGEX REPLACE "(................................)" "\\1\n" hex "${hex}")
string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," hex "${hex}")
file(WRITE ${OUT} "const unsigned char ${SYM}[] = {\n${hex}\n};\n")
