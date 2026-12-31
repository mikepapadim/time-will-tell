///usr/bin/env -S -u TORNADOVM_HOME jbang "$0" "$@" ; exit $?
//JAVA 25+
//DESCRIPTION Nine neural networks learn who lives how long, and you watch, in Java on the GPU. Quarkus, jitNN, TornadoVM
//DEPS io.quarkus:quarkus-bom:4.0.1@pom
//DEPS io.quarkus:quarkus-rest-jackson
//DEPS io.quarkus:quarkus-websockets-next
//DEPS ai.beestream:jitnn-nn:0.3.0
//DEPS io.github.beehive-lab:tornado-api:8.3.1-jdk22plus
//DEPS io.github.beehive-lab:tornado-runtime:8.3.1-jdk22plus
//DEPS io.github.beehive-lab:tornado-drivers-cuda:8.3.1-jdk22plus
//DEPS io.github.beehive-lab:tornado-drivers-metal:8.3.1-jdk22plus
//DEPS io.github.beehive-lab:tornado-cublas:8.3.1-jdk22plus
//DEPS io.github.beehive-lab:tornado-cudnn:8.3.1-jdk22plus
//DEPS io.github.beehive-lab:tornado-mlx:8.3.1-jdk22plus
//SOURCES src/main/java/demo/tell/Main.java
//SOURCES src/main/java/demo/tell/RaceApi.java
//SOURCES src/main/java/demo/tell/Race.java
//SOURCES src/main/java/demo/tell/RaceSocket.java
//SOURCES src/main/java/demo/tell/Start.java
//SOURCES src/main/java/demo/tell/survival/Causes.java
//SOURCES src/main/java/demo/tell/survival/Curves.java
//SOURCES src/main/java/demo/tell/survival/Labels.java
//SOURCES src/main/java/demo/tell/survival/Losses.java
//SOURCES src/main/java/demo/tell/survival/Method.java
//SOURCES src/main/java/demo/tell/survival/Network.java
//SOURCES src/main/java/demo/tell/survival/Scores.java
//SOURCES src/main/java/demo/tell/survival/Study.java
//SOURCES src/main/java/demo/tell/survival/Targets.java
//FILES META-INF/resources/app.js=src/main/resources/META-INF/resources/app.js
//FILES META-INF/resources/index.html=src/main/resources/META-INF/resources/index.html
//FILES META-INF/resources/style.css=src/main/resources/META-INF/resources/style.css
//FILES application.properties=src/main/resources/application.properties
//FILES code/Losses.java=src/main/java/demo/tell/survival/Losses.java
//FILES code/Scores.java=src/main/java/demo/tell/survival/Scores.java
//COMPILE_OPTIONS -parameters
//RUNTIME_OPTIONS --enable-native-access=ALL-UNNAMED --add-modules=jdk.incubator.vector -XX:MaxDirectMemorySize=16g
